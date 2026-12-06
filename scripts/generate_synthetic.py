"""Generate the configured, clearly labelled synthetic transaction dataset."""
from src.synthetic.generate_data import generate_synthetic_data
from src.utils.config import load_config
from src.utils.logging_config import configure_logging


def main() -> None:
    """Generate synthetic rows using the repository configuration."""
    configure_logging()
    config = load_config()
    generate_synthetic_data(
        rows=int(config["project"]["sample_rows"]),
        seed=int(config["project"]["random_seed"]),
        output=config["paths"]["synthetic"],
    )


if __name__ == "__main__":
    main()
