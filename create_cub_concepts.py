"""
Script to create combined CUB concept set from:
1. CUB-200-2011 original 312 attributes (expert-annotated)
2. Label-Free CBM generated concepts (cub_filtered.txt)

The combined concept set provides richer semantic coverage for CB-NCD.
"""

import os
import random
import re
from pathlib import Path


def convert_cub_attribute_to_natural_language(attribute_str):
    """
    Convert CUB attribute format to CLIP-friendly natural language.

    Examples:
        has_bill_shape::curved_(up_or_down) -> curved bill shape
        has_wing_color::blue -> blue wing color
        has_breast_pattern::spotted -> spotted breast pattern
        has_size::large_(16_-_32_in) -> large size
    """
    # Remove the index number if present (e.g., "1 has_bill_shape::curved")
    if ' ' in attribute_str:
        parts = attribute_str.split(' ', 1)
        if parts[0].isdigit():
            attribute_str = parts[1]

    # Parse the attribute format: has_X::Y
    match = re.match(r'has_(\w+)::(.+)', attribute_str)
    if not match:
        return None

    body_part = match.group(1)  # e.g., "bill_shape", "wing_color"
    value = match.group(2)       # e.g., "curved_(up_or_down)", "blue"

    # Clean up the value
    # Remove parenthetical info like (up_or_down), (16_-_32_in)
    value = re.sub(r'\([^)]+\)', '', value)
    # Replace underscores with spaces
    value = value.replace('_', ' ').strip()
    # Replace dashes with spaces
    value = value.replace('-', ' ')

    # Clean up body part
    body_part = body_part.replace('_', ' ')

    # Generate natural language description
    # Format: "{value} {body_part}" e.g., "blue wing color", "curved bill shape"
    concept = f"{value} {body_part}".strip()

    # Clean up multiple spaces
    concept = re.sub(r'\s+', ' ', concept)

    return concept


def load_cub_original_attributes(attributes_file):
    """Load and convert CUB original 312 attributes."""
    concepts = []

    with open(attributes_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            concept = convert_cub_attribute_to_natural_language(line)
            if concept:
                concepts.append(concept)

    print(f"Loaded {len(concepts)} concepts from CUB original attributes")
    return concepts


def load_label_free_concepts(concepts_file):
    """Load Label-Free CBM generated concepts."""
    concepts = []

    with open(concepts_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                concepts.append(line)

    print(f"Loaded {len(concepts)} concepts from Label-Free CBM")
    return concepts


def filter_non_bird_concepts(concepts):
    """
    Filter out concepts that are clearly not related to birds.
    Some Label-Free CBM concepts may be noise.
    """
    non_bird_keywords = [
        'keyboard', 'trackpad', 'mouse', 'mohs hardness', 'crystalline',
        'refractive index', 'dispersion', 'rectangular shape', 'spider',
        'antennae', 'built-in', 'translucent', 'clear or translucent'
    ]

    filtered = []
    removed = []

    for concept in concepts:
        concept_lower = concept.lower()
        is_noise = any(keyword in concept_lower for keyword in non_bird_keywords)

        if is_noise:
            removed.append(concept)
        else:
            filtered.append(concept)

    if removed:
        print(f"Filtered out {len(removed)} non-bird concepts:")
        for r in removed[:10]:  # Show first 10
            print(f"  - {r}")
        if len(removed) > 10:
            print(f"  ... and {len(removed) - 10} more")

    return filtered


def deduplicate_concepts(concepts):
    """
    Remove duplicate concepts (case-insensitive).
    Also removes very similar concepts.
    """
    seen = set()
    unique = []

    for concept in concepts:
        # Normalize for comparison
        normalized = concept.lower().strip()
        # Remove common prefixes for comparison
        normalized = re.sub(r'^(a |an |the |has )', '', normalized)

        if normalized not in seen:
            seen.add(normalized)
            unique.append(concept)

    print(f"Deduplicated: {len(concepts)} -> {len(unique)} concepts")
    return unique


def main():
    # Paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Input files
    cub_attributes_file = Path("/Users/ifratmitul/Downloads/CUB_200_2011 (1)/attributes.txt")
    label_free_concepts_file = project_root / "concept-data" / "concept_sets" / "cub_filtered.txt"

    # Output file
    output_file = project_root / "concept-data" / "concept_sets" / "cub_combined_v2.txt"

    # Check if CUB attributes file exists in the dataset folder as fallback
    if not cub_attributes_file.exists():
        cub_attributes_file = script_dir / "CUB_200_2011" / "attributes" / "attributes.txt"

    if not cub_attributes_file.exists():
        print(f"Warning: CUB attributes file not found at {cub_attributes_file}")
        print("Please ensure attributes.txt is available.")
        print("You can download it from the CUB-200-2011 dataset.")

        # Try to copy from Downloads if available
        downloads_path = Path("dataset/CUB_200_2011/attributes.txt")
        if downloads_path.exists():
            cub_attributes_file = downloads_path
            print(f"Found attributes file at: {cub_attributes_file}")
        else:
            return

    print("=" * 60)
    print("Creating Combined CUB Concept Set for CB-NCD")
    print("=" * 60)
    print()

    # Load concepts from both sources
    all_concepts = []

    # 1. Load CUB original attributes
    print("Loading CUB original attributes...")
    cub_concepts = load_cub_original_attributes(cub_attributes_file)
    all_concepts.extend(cub_concepts)
    print()

    # 2. Load Label-Free CBM concepts
    # print("Loading Label-Free CBM concepts...")
    # if label_free_concepts_file.exists():
    #     lf_concepts = load_label_free_concepts(label_free_concepts_file)
    #     all_concepts.extend(lf_concepts)
    # else:
    #     print(f"Warning: Label-Free concepts file not found at {label_free_concepts_file}")
    # print()

    # 2. Filter non-bird concepts
    print("Filtering non-bird concepts...")
    all_concepts = filter_non_bird_concepts(all_concepts)
    print()

    # 3. Deduplicate
    print("Removing duplicates...")
    all_concepts = deduplicate_concepts(all_concepts)
    print()

    # 4. Shuffle randomly
    print("Shuffling concepts randomly...")
    random.seed(42)  # For reproducibility
    random.shuffle(all_concepts)
    print()

    # 5. Save to output file
    print(f"Saving {len(all_concepts)} concepts to {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for concept in all_concepts:
            f.write(concept + '\n')

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total concepts: {len(all_concepts)}")
    print(f"Output file: {output_file}")
    print()
    print("Sample concepts (first 20):")
    for i, concept in enumerate(all_concepts[:20], 1):
        print(f"  {i:3}. {concept}")
    print()
    print("Done!")


if __name__ == "__main__":
    main()
