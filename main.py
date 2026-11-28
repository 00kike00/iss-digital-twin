import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from iss_digital_twin.backend import main  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISS Digital Twin")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Activa también la grabación a Parquet mientras corre el gemelo web",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=ROOT_DIR / "data" / "parquet",
        help="Carpeta de salida para Parquet",
    )
    args = parser.parse_args()
    main(enable_recording=args.record, parquet_dir=args.parquet_dir)