from pathlib import Path

RANDOM_STATE = 52
N_MFCC = 13
TEST_SIZE = 0.2
CV_FOLDS = 3
N_JOBS = -1

SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR.parent / "dataset"
DATA_PATH = str(DATASET_DIR / "merge_dataset" / "*.wav")
OUTPUT_DIR = str(SCRIPT_DIR / "coursework_results")


def get_feature_names(n_mfcc: int = N_MFCC, n_contrast_bands: int = 6) -> list[str]:
    mfcc_mean = [f"mfcc_mean_{i + 1}" for i in range(n_mfcc)]
    mfcc_std = [f"mfcc_std_{i + 1}" for i in range(n_mfcc)]
    delta_mfcc = [f"delta_mfcc_{i + 1}" for i in range(n_mfcc)]
    spectral_contrast = [f"spectral_contrast_{i + 1}" for i in range(n_contrast_bands + 1)]
    spectral = [
        "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
        "spectral_flatness",
    ]
    return mfcc_mean + mfcc_std + delta_mfcc + spectral + spectral_contrast + ["zero_crossing_rate", "rms"]


FEATURE_NAMES = get_feature_names()
SAMPLE_RATE = 22050
BENCHMARK_DIR = SCRIPT_DIR / "comparison_results"
N_SPLITS = 5
