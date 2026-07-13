from pathlib import Path
from sanity_check import visualize_sample_chips

# Test the sanity check on prepared data
prepared_dir = Path("/Users/anaisjoubert/Desktop/prepared")
output_dir = Path("/Users/anaisjoubert/Desktop/sanity_check_output")

output, num_sampled = visualize_sample_chips(
    chips_dir=prepared_dir,
    sample_size=10,
    output_dir=output_dir
)

print(f"✅ Done! Processed {num_sampled} images")
print(f"📁 Output: {output}")

