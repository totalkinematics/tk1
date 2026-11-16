"""Download the vendor models this design is built around into cad/vendor/.

RobStride's STEP models and manuals are RobStride's property and are not redistributed in this repo.
The SO-101 gripper and STS3215 servo models come from TheRobotStudio/SO-ARM100 (Apache-2.0). Every
file is pinned to one commit and verified by SHA-256, so a silent upstream change fails here instead
of producing brackets that do not fit.

Usage: uv run python -m tools.fetch_vendor
"""

from __future__ import annotations

import hashlib
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

VENDOR_ROOT = Path(__file__).resolve().parent.parent / "cad" / "vendor"


@dataclass(frozen=True)
class Source:
    """Files pinned to one commit of one public GitHub repository."""

    folder: str
    repo: str
    commit: str
    files: tuple[tuple[str, str], ...]

    @property
    def base(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/"

    def local_path(self, repo_path: str) -> Path:
        return VENDOR_ROOT / self.folder / Path(repo_path).name


ROBSTRIDE = Source(
    folder="robstride",
    repo="RobStride/Product_Information",
    commit="40d43fdd15d397a446c70e550d1fd0a3700c2c44",
    files=(
        (
            "Product Literature/CAN2.0/EL05/el05.stp",
            "9c1b24183bbf1dfce6a03e03e2484e6589874cc30a5179122a9eea21d0656033",
        ),
        (
            "Product Literature/CAN2.0/RS00/RS00-20261030.stp",
            "161ddbd84d04e7fa2731b0fb9a656e1c3a16cbcaba605d93f8805373cfc2c8c0",
        ),
        (
            "Product Literature/CAN2.0/RS02/RS02-20261030.stp",
            "f61dd4bf823615a6628d0ee1de612f7f45ac280c38231ca65c3d43f0bf4c5853",
        ),
        (
            "Product Literature/CAN2.0/RS03/RS03-20261030.stp",
            "405507c7c2abde1f5b5c0e3a40aab4f921d67c3b34506573524a624b07571301",
        ),
        (
            "Product Literature/CAN2.0/RS06/RS06-20261030.stp",
            "ed0c0517d9714ff9087cd675708e260b39f5e5e32523e10b3e2ebcbf7bf84cd1",
        ),
        (
            "Product Literature/canhub/3D_CANHUB_V03_2025-10-13.step",
            "ed7253865243b1fd027e69046b3ef1390076df557157cceb0e56fd6d90d4bc5a",
        ),
        (
            "Product Literature/powerBoard/POWER_PCB_V1.3_1105.step",
            "7dd43b5cc8311a7e547cbf646fa44617be04e9d3496a9f08ce881e508275814e",
        ),
        (
            "Product Literature/dischargeModule/dischargemodule.step",
            "ec59b0ea1eac8c19e5b829539be365bfbdde9fb4564e4144d79ceee2c65b1518",
        ),
        (
            "Product Literature/CAN2.0/EL05/EL05User Manual260713.pdf",
            "0497aae0b068d9b13444e1c12464a7613ee3db103adfbc95ca1710e310cbae26",
        ),
        (
            "Product Literature/CAN2.0/RS00/RS00User Manual260713.pdf",
            "47d0ae5c909df2d989b0485c870d36900b9e17c72e608efeb3e13b6e98953832",
        ),
        (
            "Product Literature/CAN2.0/RS02/RS02User Manual260713.pdf",
            "87baa04792996978d1d4edc4176cd583e695e8bc09a65f97fc982b2e0a7f71b7",
        ),
        (
            "Product Literature/CAN2.0/RS03/RS03User Manual261013.pdf",
            "53fca37a717b0717d059e7227b53d7d6d2ab9a32fea790ce0c1896527347a1ff",
        ),
        (
            "Product Literature/CAN2.0/RS06/RS06User Manual260713.pdf",
            "f2790b989d7aa3f1ecee321b0ca773db18f07a7b1da647b38cb714d361d32b2f",
        ),
        (
            "Product Literature/powerBoard/Power supply board instructionsV1.3_20251226.pdf",
            "40e9c3073eaeb3d66e01044691ee790fcf47aef0b13f5dd165358d26638622e5",
        ),
        (
            "Product Literature/dischargeModule/Discharge Module User Manual V1.0.pdf",
            "31163afcbb9a87c0bc78314b977e597cbd06b7cf0b27f8bd7968d656e557754f",
        ),
    ),
)

SO101 = Source(
    folder="so101",
    repo="TheRobotStudio/SO-ARM100",
    commit="a758567c3978dfeefe282ede0500085a48fe8f78",
    files=(
        ("STEP/SO100/STS3215_03a.step", "cacd717c2f22bec856fdace2c3bc9fa58084d54b6e70378eae90562f34df93ef"),
        (
            "STEP/SO101/Follower_Specific/Wrist_Roll_Follower_SO101.step",
            "b7f9d59f7991f425fff784eab07f0bf65471903dd6d6177e7cb109bebcd02b35",
        ),
        (
            "STEP/SO101/Follower_Specific/Moving_Jaw_SO101.step",
            "dff53ace072470c9a6c84dbb68dd84f9fd0959429f181905d9d05fe3007549b5",
        ),
        (
            "Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.step",
            "abba98321af20b6aadf0a82ac3758a27745efae047c662489026c6991f241f38",
        ),
        ("LICENSE", "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
    ),
)

SOURCES = (ROBSTRIDE, SO101)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(source: Source, repo_path: str, expected: str) -> str:
    target = source.local_path(repo_path)
    if target.exists() and sha256(target) == expected:
        return "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(source.base + urllib.parse.quote(repo_path), timeout=120) as response:
        partial.write_bytes(response.read())
    actual = sha256(partial)
    if actual != expected:
        partial.unlink()
        raise SystemExit(
            f"{source.repo}/{repo_path}: SHA-256 {actual} does not match the pinned {expected}. "
            "The upstream file changed. Re-verify the parts that mate with it before repinning."
        )
    partial.replace(target)
    return "downloaded"


def main() -> int:
    for source in SOURCES:
        for repo_path, expected in source.files:
            print(
                f"{fetch(source, repo_path, expected):>10}  {source.folder}/{source.local_path(repo_path).name}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
