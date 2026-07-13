"""
Script to safely add sanity-check integration to main.py
"""

# Read main.py
with open('main.py', 'r') as f:
    lines = f.readlines()

# Find where to add import (after line with "from data.augment import augment_training_data")
import_idx = None
for i, line in enumerate(lines):
    if 'from data.augment import augment_training_data' in line:
        import_idx = i
        break

if import_idx is not None:
    lines.insert(import_idx + 1, 'from sanity_check import visualize_sample_chips\n')
    print("✅ Import added")

# Find where to add function call (before "# ── 6  Class Balancing")
func_idx = None
for i, line in enumerate(lines):
    if '# ── 6  Class Balancing' in line:
        func_idx = i
        break

if func_idx is not None:
    sanity_check_code = '''    # ── 5.5  Sanity Check (NEW) ──────────────────────────────────────────────
    print_header(5.5, T, "Sanity Check: Label Visualization")
    print_step("Generating sample visualizations for manual verification...")
    
    sanity_output, num_sampled = visualize_sample_chips(
        chips_dir=proj_cfg.prepared_dir,
        sample_size=10,
        output_dir=proj_cfg.project_dir / "sanity_check"
    )
    
    print_success(
        f"✅ Sanity check complete! {num_sampled} sample chips visualized.\\n"
        f"📁 Check: {sanity_output}\\n"
        f"💡 Review the labeled images to verify chip generation is correct."
    )

'''
    lines.insert(func_idx, sanity_check_code)
    print("✅ Sanity check function call added")

# Write back
with open('main.py', 'w') as f:
    f.writelines(lines)

print("✅ main.py updated successfully!")

