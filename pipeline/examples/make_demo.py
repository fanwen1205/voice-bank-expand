"""Create three local PCM fixtures to exercise import, preflight and S1."""

import argparse
from array import array
import csv
import math
from pathlib import Path
import sys
import wave

from pipeline.src.shared.common import store_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="全新的临时输入目录")
    target = parser.parse_args().out.resolve()
    target.mkdir(parents=True, exist_ok=False)
    with (target / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        csv_out = csv.writer(file)
        csv_out.writerow(("audio_id", "audio_path"))
        for name, rate, volume in (("valid", 24000, 5000), ("low", 16000, 5000), ("silent", 24000, 0)):
            data = array(
                "h", (round(volume * math.sin(2 * math.pi * 330 * t / rate)) for t in range(rate * 2))
            )
            if sys.byteorder != "little":
                data.byteswap()
            with wave.open(str(target / (name + ".wav")), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(data.tobytes())
            csv_out.writerow((name, name + ".wav"))
    store_json(
        target / "demo.json",
        dict(
            dataset="Demo",
            language="en",
            envs={"basic": sys.executable},
            stages={
                "s1": {"workers": 1, "min_sr": 24000, "min_bits": 16, "silence_peak_dbfs": -60},
                "s6": {"mode": "dual_asr"},
            },
        ),
    )
    print(f"已生成 {target}。仅用于 S0/S1 格式验收，预期通过 1 条。")


if __name__ == "__main__":
    main()
