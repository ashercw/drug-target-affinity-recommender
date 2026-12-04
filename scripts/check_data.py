"""M0 sanity check: load the cleaned data through the dtta adapter and
print headline numbers. Run from the project root:

    python3 scripts/check_data.py

If this prints the expected counts with no error, the data interface is sound
and later modules can rely on it.
"""
import _path  # noqa: F401  (puts ../src on sys.path)

from pandas.api.types import is_numeric_dtype

from dtta import DATASETS, set_seed, load_pairs, describe
from dtta.config import SCORE_DISPLAY_NAME

# Expected values, taken from the dataset documentation and the EDA. We assert on the
# structural ones so a corrupted or wrong file is caught immediately.
EXPECTED = {
    "davis": {"ligands": 68, "targets": 442, "observed_pairs": 30056},
    "kiba": {"ligands": 2111, "targets": 229, "observed_pairs": 118254},
}


def main() -> None:
    set_seed()
    print("Checking cleaned data through the dtta.io adapter\n" + "=" * 52)

    for dataset in DATASETS:
        facts = describe(dataset)
        expected = EXPECTED[dataset]

        # Hard checks: structure must match exactly.
        for key, want in expected.items():
            got = facts[key]
            assert got == want, f"{dataset} {key}: expected {want}, got {got}"

        # Soft checks: print the rest for the eye.
        score_name = SCORE_DISPLAY_NAME[dataset]
        print(
            f"\n{dataset.upper():5s}  ligands={facts['ligands']:5d}  targets={facts['targets']:4d}  "
            f"pairs={facts['observed_pairs']:7d}  density={facts['density']:.4f}"
        )
        print(
            f"       {score_name}: min={facts['score_min']:.3f}  median={facts['score_median']:.3f}  "
            f"max={facts['score_max']:.3f}  censored={100 * facts['censored_fraction']:.1f}%"
        )

        # Confirm the id-level file loads and that IDs really are strings.
        id_table = load_pairs(dataset, "id")
        assert not is_numeric_dtype(id_table["ligand_id"]), \
            "ligand_id was parsed as a number; it must be read as text"

        # The sequence-level file is an EDA output and is not used by the
        # Task 2/3 pipeline, so report it only if it is present.
        try:
            seq_rows = len(load_pairs(dataset, "sequence"))
            seq_note = f"sequence-level rows={seq_rows:7d}"
        except FileNotFoundError:
            seq_note = "sequence-level file not present (optional, unused by Task 2/3)"
        print(f"       id-level rows={len(id_table):7d}   {seq_note}")

    print("\nAll structural checks passed. Data interface is ready.")


if __name__ == "__main__":
    main()
