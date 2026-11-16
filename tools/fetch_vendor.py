"""Download RobStride's official STEP models and manuals into cad/vendor/.

The files are RobStride's property and are not redistributed in this repo. They are pinned to one
commit of github.com/RobStride/Product_Information and verified by SHA-256, so a silent upstream
change to an actuator model fails here instead of producing brackets that do not fit.

Usage: uv run python -m tools.fetch_vendor
"""

from __future__ import annotations

import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

COMMIT = "40d43fdd15d397a446c70e550d1fd0a3700c2c44"
BASE = f"https://raw.githubusercontent.com/RobStride/Product_Information/{COMMIT}/"
VENDOR_DIR = Path(__file__).resolve().parent.parent / "cad" / "vendor" / "robstride"

FILES: tuple[tuple[str, str], ...] = (
    ("Product Literature/CAN2.0/EL05/el05.stp", "9c1b24183bbf1dfce6a03e03e2484e6589874cc30a5179122a9eea21d0656033"),
    ("Product Literature/CAN2.0/RS00/RS00-20261030.stp", "161ddbd84d04e7fa2731b0fb9a656e1c3a16cbcaba605d93f8805373cfc2c8c0"),
    ("Product Literature/CAN2.0/RS02/RS02-20261030.stp", "f61dd4bf823615a6628d0ee1de612f7f45ac280c38231ca65c3d43f0bf4c5853"),
    ("Product Literature/CAN2.0/RS03/RS03-20261030.stp", "405507c7c2abde1f5b5c0e3a40aab4f921d67c3b34506573524a624b07571301"),
    ("Product Literature/CAN2.0/RS06/RS06-20261030.stp", "ed0c0517d9714ff9087cd675708e260b39f5e5e32523e10b3e2ebcbf7bf84cd1"),
    ("Product Literature/canhub/3D_CANHUB_V03_2025-10-13.step", "ed7253865243b1fd027e69046b3ef1390076df557157cceb0e56fd6d90d4bc5a"),
    ("Product Literature/powerBoard/POWER_PCB_V1.3_1105.step", "7dd43b5cc8311a7e547cbf646fa44617be04e9d3496a9f08ce881e508275814e"),
    ("Product Literature/dischargeModule/dischargemodule.step", "ec59b0ea1eac8c19e5b829539be365bfbdde9fb4564e4144d79ceee2c65b1518"),
    ("Product Literature/CAN2.0/EL05/EL05User Manual260713.pdf", "0497aae0b068d9b13444e1c12464a7613ee3db103adfbc95ca1710e310cbae26"),
    ("Product Literature/CAN2.0/RS00/RS00User Manual260713.pdf", "47d0ae5c909df2d989b0485c870d36900b9e17c72e608efeb3e13b6e98953832"),
    ("Product Literature/CAN2.0/RS02/RS02User Manual260713.pdf", "87baa04792996978d1d4edc4176cd583e695e8bc09a65f97fc982b2e0a7f71b7"),
    ("Product Literature/CAN2.0/RS03/RS03User Manual261013.pdf", "53fca37a717b0717d059e7227b53d7d6d2ab9a32fea790ce0c1896527347a1ff"),
    ("Product Literature/CAN2.0/RS06/RS06User Manual260713.pdf", "f2790b989d7aa3f1ecee321b0ca773db18f07a7b1da647b38cb714d361d32b2f"),
    ("Product Literature/powerBoard/Power supply board instructionsV1.3_20251226.pdf", "40e9c3073eaeb3d66e01044691ee790fcf47aef0b13f5dd165358d26638622e5"),
    ("Product Literature/dischargeModule/Discharge Module User Manual V1.0.pdf", "31163afcbb9a87c0bc78314b977e597cbd06b7cf0b27f8bd7968d656e557754f"),
)


def local_path(repo_path: str) -> Path:
    return VENDOR_DIR / Path(repo_path).name


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(repo_path: str, expected: str) -> str:
    target = local_path(repo_path)
    if target.exists() and sha256(target) == expected:
        return "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(BASE + urllib.parse.quote(repo_path), timeout=120) as response:
        partial.write_bytes(response.read())
    actual = sha256(partial)
    if actual != expected:
        partial.unlink()
        raise SystemExit(
            f"{repo_path}: SHA-256 {actual} does not match the pinned {expected}. "
            "RobStride changed the file. Re-verify spec/actuators.py against the new model before repinning."
        )
    partial.replace(target)
    return "downloaded"


def main() -> int:
    for repo_path, expected in FILES:
        print(f"{fetch(repo_path, expected):>10}  {local_path(repo_path).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
