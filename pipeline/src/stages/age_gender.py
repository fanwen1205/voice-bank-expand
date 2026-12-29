"""离线加载 audEERING 的 24 层年龄与性别模型。直接运行本模块可验证部署。"""
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2PreTrainedModel

from pipeline.src.shared.common import ROOT


MODEL_DIR = ROOT / "model" / "wav2vec2-large-robust-24-ft-age-gender"
SAMPLE_RATE = 16_000


def prediction_head(width, outputs):
    # 推理时 dropout 关闭。层名与发布权重中的参数名对应。
    return nn.Sequential(OrderedDict([
        ("dense", nn.Linear(width, width)),
        ("activation", nn.Tanh()),
        ("out_proj", nn.Linear(width, outputs)),
    ]))


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = prediction_head(config.hidden_size, 1)
        self.gender = prediction_head(config.hidden_size, len(config.id2label))
        self.post_init()

    def forward(self, input_values):
        """输入等长、已归一化的 16 kHz 单声道波形，返回年龄分数和三类概率。"""
        frames = self.wav2vec2(input_values).last_hidden_state
        pooled = frames.mean(dim=1)
        return self.age(pooled), self.gender(pooled).softmax(dim=-1)


def load_model():
    """加载本地发布权重并核对模型、采样率和类别顺序。"""
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_DIR, local_files_only=True)
    model, info = AgeGenderModel.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise RuntimeError(f"模型加载异常 {field}={info[field]}")
    if extractor.sampling_rate != SAMPLE_RATE or model.config.id2label != {
        0: "female", 1: "male", 2: "child",
    }:
        raise ValueError("预处理采样率或输出类别与模型发布版本不符")

    return extractor, model.eval()


def self_check():
    """用作者模型卡中的一秒全零信号复现四项输出。"""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    extractor, model = load_model()
    signal = np.zeros(SAMPLE_RATE, dtype=np.float32)
    inputs = extractor(signal, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.inference_mode():
        age, probabilities = model(inputs.input_values)
    scores = torch.cat((age, probabilities), dim=1).numpy()
    expected = [[0.33793038, 0.2715511, 0.2275236, 0.5009253]]
    np.testing.assert_allclose(scores, expected, rtol=0, atol=0.001)
    print("CPU 离线自检通过。合成信号的年龄分数及三类概率均与官方示例相符。")


if __name__ == "__main__":
    self_check()
