"""Industrial surface defect inspection pipeline (NEU-DET)."""

CLASSES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
