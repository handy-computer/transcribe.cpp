# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "soundfile"]
# ///
"""Download the FLEURS clips used by the TinyASR golden manifests.

The clips are not committed.  Run this once before ``scripts/validate.py`` for
the ``tinyasr`` family::

    uv run scripts/fetch_tinyasr_samples.py

Each clip is written to ``samples/fleurs-<code>.wav`` as 16 kHz mono PCM16 and
checked against the SHA-256 of the clip the recorded results used.  Source:
google/fleurs, validation (dev) split, CC-BY-4.0.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

import soundfile as sf

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TAR_URL = "https://huggingface.co/datasets/google/fleurs/resolve/{rev}/data/{config}/audio/dev.tar.gz"
ROWS_URL = "https://datasets-server.huggingface.co/rows?"

# code: (FLEURS config, file name in dev.tar.gz, datasets-server row, SHA-256).
# The row is a cheaper way to get one clip; None means read the archive.
CLIPS = {
    "af": (
        "af_za",
        "10243858405131987288.wav",
        3,
        "ab1612f2d739c73c6d1949ae0d68c5710cea9099ae33bb44500584fbaf8671e4",
    ),
    "am": (
        "am_et",
        "10070060210745915655.wav",
        0,
        "920152689b64dd984f5945d3834e3e7d2b59df2979d11e6d8263bd56deb0bedf",
    ),
    "ar": (
        "ar_eg",
        "10267575737816936473.wav",
        3,
        "d8ad38e21dd8e5a62c60d1e7dfe6fda35f0fa4f5e90f803057b9d81bf57a6911",
    ),
    "as": (
        "as_in",
        "10069197733036396233.wav",
        None,
        "2e7926cd836a0ea9d387d0fde84b9ff073cebe42a25202ea9dd1d0ea0c0c9f4d",
    ),
    "az": (
        "az_az",
        "1001164909909643102.wav",
        None,
        "50b7a62155f523834ead9db683460083aaf7151285d327dbd6d3f66cef6a6bd0",
    ),
    "be": (
        "be_by",
        "10036370007862814854.wav",
        None,
        "91a3464094c32db0b08ddb567550429ac14099d93e244d812168ccb365234af7",
    ),
    "bg": (
        "bg_bg",
        "1017096424345212979.wav",
        4,
        "dee6745d8dae8c3e1a5ec209e28a82082fac3a6d8d7028728223bc3e85733199",
    ),
    "bn": (
        "bn_in",
        "10040842285215808423.wav",
        None,
        "e2dd8ed80b26d9d4f793211e928f459b8f302a4d5ef32c26706464c96d999b1a",
    ),
    "bs": (
        "bs_ba",
        "10042024963401505302.wav",
        None,
        "c9b8f194c752b8764062e7f9bd65848c95ca8c4b8d3b6379b094655a63e36662",
    ),
    "cs": (
        "cs_cz",
        "10051880807723631411.wav",
        1,
        "7c9bbf28573a73cf21443886aeb7f76afc6709b05065b9c88d6e5994f7e2a4e8",
    ),
    "da": (
        "da_dk",
        "10113084881655228475.wav",
        1,
        "45497aad7780c3df85269ff6426e10809a334eb9e2fe029ed282e1b9273ce4da",
    ),
    "el": (
        "el_gr",
        "10187434174176415410.wav",
        0,
        "b4824ff1325af43f8453bea0f28d531a089d37e13abfea565d116cfa7aced660",
    ),
    "et": (
        "et_ee",
        "10116516891483200485.wav",
        6,
        "cdfedf0be5a3b5f4315aea7d61df18718e61f620bf4bb4d59fa72c27436fbd5a",
    ),
    "fa": (
        "fa_ir",
        "10049006222377318397.wav",
        None,
        "9f45319637cb35ed26820942cfc6e964b5fdc726640cdaa6e4270331b162a360",
    ),
    "fi": (
        "fi_fi",
        "10047391616305510130.wav",
        None,
        "cf05927fdde39dda9d78ee1f928ba069c0a43a0424968b92a01bf84a4553ed97",
    ),
    "gu": (
        "gu_in",
        "10175145172467691870.wav",
        1,
        "47baa4c71bee54ea0da3b9e9b5fc983d1f5d60bf3aa86303d0fa6e504247c71d",
    ),
    "he": (
        "he_il",
        "1019693691850823222.wav",
        3,
        "36a5ea8ca1a64a8a7d265b2d98a0ee373cdc7ac404f3ddd027548b163d27c830",
    ),
    "hi": (
        "hi_in",
        "10211077472389368581.wav",
        3,
        "ecd8f2859e4e60d0dae18ee92796c6b839dfa245fdea93684477b7518d863005",
    ),
    "hr": (
        "hr_hr",
        "10379937929446028890.wav",
        6,
        "630296e4c40574fddf162b2f5b12f0f3b87de1276b088b8f412e6e6673c629a5",
    ),
    "hu": (
        "hu_hu",
        "10011453964663514159.wav",
        None,
        "6c15190477a9dcc8af2ee90cbc19384bbe3ad52ff2c0e44dc8d11e44268c6541",
    ),
    "hy": (
        "hy_am",
        "10040723975064123890.wav",
        0,
        "3acde4165a8db69f72279f8170da07505ee9d403f41c03a65b9deb86fcf3eace",
    ),
    "is": (
        "is_is",
        "13251554734104424317.wav",
        3,
        "b93c6aab7da712056547c75b5f11f124030747813c2722541a5c273221c95c35",
    ),
    "it": (
        "it_it",
        "10017639081645832204.wav",
        None,
        "82129b348cfd45786820efe43f12a85bd4439fc1cb3a543b3d5a295a8acf2415",
    ),
    "ka": (
        "ka_ge",
        "10027356231711165633.wav",
        0,
        "5fa0ed1f0f0bbdbf712dcac78306114e98d3f3d8e73eaeab7a1cdd0ca0394e33",
    ),
    "kk": (
        "kk_kz",
        "1003567887281500142.wav",
        None,
        "cbdff8dae48c4ef039d92deb4d960b4bdd8c2bfc0279f956012cf550ace0b583",
    ),
    "km": (
        "km_kh",
        "10054233339549002961.wav",
        0,
        "6f16e7270f634d4f60c9a0244dcd3f2aea661bccc2a159ea77ceb3ed8d2e35e9",
    ),
    "kn": (
        "kn_in",
        "10383119337675324247.wav",
        6,
        "b3a64903e868287481201f48f4823902382b0a57e8f602a5f70d5b6685a2dd21",
    ),
    "ko": (
        "ko_kr",
        "10171268745771502507.wav",
        1,
        "df399239a20404722bafdc8a7ae6b4c7fdbe423d6b52b76c5bcce2977720a1d0",
    ),
    "ku": (
        "ckb_iq",
        "10345599881405405720.wav",
        5,
        "78e447677fec089bd55c0c9ade3485f26efa965bce41064979e9486e079240f3",
    ),
    "ky": (
        "ky_kg",
        "10008952308856727947.wav",
        None,
        "bae89f1d75c709ea0d264b9d8af6b7764e963f73363a19d0e71c596b06fab273",
    ),
    "lo": (
        "lo_la",
        "10506846278524011447.wav",
        5,
        "79d6ab62296587e574a2586bb451bf50847ae4245ae1534b62032a573a9c0878",
    ),
    "lt": (
        "lt_lt",
        "10159525510147288771.wav",
        6,
        "d6410c997f41c6388054d3289b654efc7a02a0461540c3f1d8d32f1cab4a45d7",
    ),
    "lv": (
        "lv_lv",
        "10119286835378148005.wav",
        1,
        "c5415267455457e4d8db4dd623b8785df48ca1133ac97a8ce8ba2070f7652938",
    ),
    "mk": (
        "mk_mk",
        "10059814560949984331.wav",
        0,
        "18f11708bf10dee7c33fb59556b4ded78dc97d57f868c85dbb08938d4ce84b6c",
    ),
    "ml": (
        "ml_in",
        "10132261924607763748.wav",
        None,
        "634a64d2cde985568f3fc4b2f34d7001c95b6862329321a946fe4b439da0585a",
    ),
    "mn": (
        "mn_mn",
        "10091438593536621816.wav",
        4,
        "431c798f71e72ce806b1438aed29b9c9c1053e05d02e1b7d6b109b05769d907a",
    ),
    "mr": (
        "mr_in",
        "10020154943353133064.wav",
        None,
        "6a2c1ff95006387e93ad4af78b54aee9aaef88fdb2b491b6754c186aa086ea7a",
    ),
    "ms": (
        "ms_my",
        "10132951218065712531.wav",
        4,
        "ef0b1fa19ab74e585666bee9a16139c7932b0b2cd8d3458600e68f97e1d0694b",
    ),
    "my": (
        "my_mm",
        "10031156686197511771.wav",
        None,
        "2968fc229f15ade8569932fc1c480de305ea6ea882ad87bfdf8af785182e9f53",
    ),
    "nl": (
        "nl_nl",
        "10148738716043084663.wav",
        0,
        "6ca4750705493dc9764f6ca83b464d14246a57ec0b61c715a851f3ef086d90f1",
    ),
    "no": (
        "nb_no",
        "10204198522148189347.wav",
        6,
        "ad474c2450f9c6627bcebbafdc32bc54c8de8ab1012be6953668c31160b05390",
    ),
    "or": (
        "or_in",
        "10174407636963181708.wav",
        6,
        "c4d3136d5323ecdb11a3e3fde71549d546cc9cea1d27b452fc5f169a4af4ad87",
    ),
    "pa": (
        "pa_in",
        "1019240085669127921.wav",
        3,
        "1e9e6e9c375a786b415489c1246e692b622ad5943e2d9ab25283c98ee7d3d7a7",
    ),
    "pl": (
        "pl_pl",
        "10555236218233565903.wav",
        4,
        "9ef4811a22099250b3d2baf487e13aaa15db3e22128c2e36aa12fa7ce09619fa",
    ),
    "pt": (
        "pt_br",
        "10165966771567591302.wav",
        2,
        "9375e27ef32637ac7044654bda0f1863fa2971641fb0ccb6ccb4ef9a56a45cd2",
    ),
    "ro": (
        "ro_ro",
        "10015838705897580692.wav",
        0,
        "a8a8798e71faf5887a2d1bb36cd1497b7de7a640494dd2cbce5c6cdee6f5a82b",
    ),
    "sk": (
        "sk_sk",
        "1045818650850347536.wav",
        7,
        "a992cca70935c66baed5d7d199fa66c2cdb65cc7bb7fefb457728b792c7d9b04",
    ),
    "sl": (
        "sl_si",
        "10098559493893917721.wav",
        4,
        "6408292006cad3475a9973906919bf23b698f36dba90fe9596176d842980573a",
    ),
    "sr": (
        "sr_rs",
        "10076923369005381088.wav",
        2,
        "3895e28acfdd56803e800b8594071e9dce5a304d6c25ffccaaf6bb11b7751e05",
    ),
    "sv": (
        "sv_se",
        "10298481855712728955.wav",
        5,
        "833fcb97b97d46800f023e6772dfc337b302907d36da65c58019b1c2adb8dc91",
    ),
    "ta": (
        "ta_in",
        "10339165458009681545.wav",
        5,
        "d0a58517f12534d9bfbdf019198abf07ecb2a046388f6612ba77233b26d1edd3",
    ),
    "te": (
        "te_in",
        "10153315959864382944.wav",
        1,
        "737965c14969197de00a0e65f2e0caf5f6fb54dcb09fedea78a4b583e4d9bb57",
    ),
    "tg": (
        "tg_tj",
        "1020099505151124798.wav",
        1,
        "5a2a1ef4938d2d8374734d3ecd814f0fabf9d2920632329f9264e87bc6eb7254",
    ),
    "th": (
        "th_th",
        "10039824435567831360.wav",
        None,
        "21d0ff4994735fcf83838f3c40590b23eee5155d423dd8eac795f2d88924b7b1",
    ),
    "tr": (
        "tr_tr",
        "10013862322662606214.wav",
        2,
        "e237ba37422febdf92cc41050d1e8485b5d67aaa1406bd7f70031a3301c8613b",
    ),
    "uk": (
        "uk_ua",
        "10188490613319561246.wav",
        3,
        "24c59af31cf7fd3fa9053a727d0a11d7a4c27686e737ceb6c54727d5e0f84f84",
    ),
    "ur": (
        "ur_pk",
        "11051399626488657102.wav",
        7,
        "c5eebe045596a3582c79f63b789f60d55a12381fb028d7803db182027696b1b5",
    ),
    "uz": (
        "uz_uz",
        "10039278052863422447.wav",
        2,
        "541b39d8b06bf7b312a6274ff0b9535bf9c29bfb93a41d2ea6248403a8be52f9",
    ),
    "vi": (
        "vi_vn",
        "10330493063020763016.wav",
        3,
        "c543eeff8723210781bc39e842b6e05ca4cb30e39d714943109c89549124b996",
    ),
    "yue": (
        "yue_hant_hk",
        "10258285385198368332.wav",
        6,
        "e39e7f02fcbd6b1d43763020ff4e4c6af39726ec46b044b688c3daf00ea4a093",
    ),
}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as response:
        return response.read()


def _from_rows(config: str, offset: int) -> bytes:
    query = urllib.parse.urlencode(
        {"dataset": "google/fleurs", "config": config, "split": "validation", "offset": offset, "length": 1}
    )
    audio = json.loads(_get(ROWS_URL + query))["rows"][0]["row"]["audio"]
    return _get((audio[0] if isinstance(audio, list) else audio)["src"])


def _from_tar(config: str, member: str) -> bytes:
    url = TAR_URL.format(rev=REVISION, config=config)
    with urllib.request.urlopen(url, timeout=180) as response:
        # Stream the archive and stop at the clip; nothing is unpacked to disk.
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for entry in archive:
                if entry.isfile() and entry.name.rsplit("/", 1)[-1] == member:
                    return archive.extractfile(entry).read()
    raise LookupError(f"{member} is not in {url}")


def _to_pcm16(source: bytes) -> bytes:
    samples, rate = sf.read(io.BytesIO(source), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {rate} Hz")
    out = io.BytesIO()
    sf.write(out, samples, rate, subtype="PCM_16", format="WAV")
    return out.getvalue()


def _fetch(config: str, member: str, row: int | None, digest: str) -> bytes:
    readers = [lambda: _from_tar(config, member)]
    if row is not None:
        readers.insert(0, lambda: _from_rows(config, row))
    errors = []
    for read in readers:
        try:
            data = _to_pcm16(read())
        except Exception as error:  # try the next source, report all at the end
            errors.append(repr(error))
            continue
        if hashlib.sha256(data).hexdigest() == digest:
            return data
        errors.append("SHA-256 mismatch")
    raise RuntimeError("; ".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("codes", nargs="*", help="clip codes such as af or yue (default: all)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "samples")
    args = parser.parse_args()
    unknown = sorted(set(args.codes) - set(CLIPS))
    if unknown:
        parser.error(f"unknown clip code(s): {', '.join(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for code in args.codes or CLIPS:
        config, member, row, digest = CLIPS[code]
        path = args.out / f"fleurs-{code}.wav"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            print(f"{path.name}: present")
            continue
        try:
            path.write_bytes(_fetch(config, member, row, digest))
        except Exception as error:
            failed.append(code)
            print(f"{path.name}: {error}", file=sys.stderr)
            continue
        print(f"{path.name}: fetched", flush=True)
    if failed:
        print(f"failed: {' '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
