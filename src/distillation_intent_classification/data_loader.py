"""Functions for loading a pinned SciCite dataset revision."""

from datasets import DatasetDict, get_dataset_config_names, load_dataset


def load_scicite_dataset(
    repository: str,
    configuration: str,
    revision: str,
    trust_remote_code: bool,
) -> tuple[DatasetDict, list[str]]:
    """Load SciCite and return both its splits and available configurations."""
    if not repository:
        raise ValueError("A Hugging Face dataset repository is required.")
    if not revision:
        raise ValueError("Pin a dataset revision for reproducible preparation.")

    configurations = get_dataset_config_names(
        repository,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    if configuration not in configurations:
        raise ValueError(
            f"Configuration {configuration!r} is not available for "
            f"{repository!r}. Available configurations: {configurations}"
        )

    dataset = load_dataset(
        repository,
        name=configuration,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected a DatasetDict with named splits, got {type(dataset).__name__}."
        )
    return dataset, configurations
