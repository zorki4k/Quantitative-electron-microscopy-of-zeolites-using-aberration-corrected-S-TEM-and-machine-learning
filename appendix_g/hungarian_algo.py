# hungarian algo script

original = np.asarray(Image.open("/home/tahmid/Downloads/trung_zsm5_png_patchified/haadf/trungtest_1_5_4.png"))
ground_truth = np.asarray(Image.open('/home/tahmid/jupyter_work/mask_work/mfi_masks/zsm5_trungtest_1_5_4_mask_final.png').convert('L'))
pred = mask

labeled_array, num_features = scipy.ndimage.label(ground_truth)
print(f"Number of distinct atom blobs (gt) detected: {num_features}")

atom_centroids = []
for region in regionprops(labeled_array):
    # region.centroid gives (row, column) coordinates
    atom_centroids.append(region.centroid)

# Convert to a NumPy array for consistent output
atom_centroids_np = np.array(atom_centroids)
refined_gt = refine_atom_positions(original, atom_centroids_np)

labeled_array, num_features = scipy.ndimage.label(pred > 0)
print(f"Number of distinct atom blobs (pred) detected: {num_features}")

atom_centroids = []
for region in regionprops(labeled_array):
    # region.centroid gives (row, column) coordinates
    atom_centroids.append(region.centroid)

# Convert to a NumPy array for consistent output
atom_centroids_np_pred = np.array(atom_centroids)
refined_pred = refine_atom_positions(original, atom_centroids_np_pred)

import tikzplotlib
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
def tikzplotlib_fix_ncols(obj):
    """
    workaround for matplotlib 3.6 renamed legend's _ncol to _ncols, which breaks tikzplotlib
    """
    if hasattr(obj, "_ncols"):
        obj._ncol = obj._ncols
    for child in obj.get_children():
        tikzplotlib_fix_ncols(child)

# Image size
image_size = 256
# Ground truth coordinates (y, x)
gt_coords = refined_gt 

# Predicted coordinates (y, x)
pred_coords = refined_pred


distance_threshold = 10.0# pixels

# Initialize lists for results
true_positives_coords_gt = []
true_positives_coords_pred = []
false_negatives_coords = []
false_positives_coords = []


if len(gt_coords) == 0 and len(pred_coords) == 0:
    print("Both ground truth and predicted coordinates are empty. No metrics can be calculated.")
elif len(gt_coords) == 0:
    false_positives_coords = pred_coords.copy()
    print(f"No ground truth atoms. All {len(pred_coords)} predicted atoms are False Positives.")
elif len(pred_coords) == 0:
    false_negatives_coords = gt_coords.copy()
    print(f"No predicted atoms. All {len(gt_coords)} ground truth atoms are False Negatives.")
else:
    
    cost_matrix_original = cdist(gt_coords, pred_coords)


    max_finite_original_distance = 0.0
    if np.isfinite(cost_matrix_original).any(): # Check if there are any finite values
        max_finite_original_distance = np.max(cost_matrix_original[np.isfinite(cost_matrix_original)])


    MAX_COST_FOR_UNMATCHABLE = max(max_finite_original_distance + 1.0, distance_threshold + 1.0, 1000.0)

    # Convert to float64 to prevent potential precision issues with very large numbers
    cost_matrix_hungarian = np.array(cost_matrix_original, dtype=np.float64)

    # Replace costs beyond the distance_threshold with the large MAX_COST_FOR_UNMATCHABLE
    # This is the key step that tells the Hungarian algorithm which pairs are "invalid".
    cost_matrix_hungarian[cost_matrix_hungarian > distance_threshold] = MAX_COST_FOR_UNMATCHABLE

    # Apply the Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix_hungarian)

    # --- Determine TP, FP, FN based on Hungarian assignment ---

    gt_matched_indices = set()
    pred_matched_indices = set()

    for r, c in zip(row_ind, col_ind):
        # A match is a TRUE POSITIVE only if its cost in the Hungarian matrix
        # is *less than* MAX_COST_FOR_UNMATCHABLE.
        # This means the original distance was <= distance_threshold.
        if cost_matrix_hungarian[r, c] < MAX_COST_FOR_UNMATCHABLE:
            true_positives_coords_gt.append(gt_coords[r])
            true_positives_coords_pred.append(pred_coords[c])
            gt_matched_indices.add(r)
            pred_matched_indices.add(c)

    true_positives_coords_gt = np.array(true_positives_coords_gt)
    true_positives_coords_pred = np.array(true_positives_coords_pred)

    # False Negatives: GT atoms not found in the optimal assignment
    for i, gt_atom in enumerate(gt_coords):
        if i not in gt_matched_indices:
            false_negatives_coords.append(gt_atom)
    false_negatives_coords = np.array(false_negatives_coords)

    # False Positives: Predicted atoms not found in the optimal assignment
    for i, pred_atom in enumerate(pred_coords):
        if i not in pred_matched_indices:
            false_positives_coords.append(pred_atom)
    false_positives_coords = np.array(false_positives_coords)



plt.figure(figsize=(10, 10))
ax = plt.gca()

base_image = np.zeros((image_size, image_size), dtype=np.uint8)


# Plot False Negatives
if len(false_negatives_coords) > 0:
    ax.plot(false_negatives_coords[:, 1], false_negatives_coords[:, 0],
            'ro', markersize=8, fillstyle='full', markerfacecolor='red', markeredgecolor='red', label='False Negatives (GT not predicted)')

# Plot False Positives
if len(false_positives_coords) > 0:
    ax.plot(false_positives_coords[:, 1], false_positives_coords[:, 0],
            'bx', markersize=8, label='False Positives (Predicted, no GT)')

# Plot True Positives and add arrows
if len(true_positives_coords_gt) > 0:
    ax.plot(true_positives_coords_gt[:, 1], true_positives_coords_gt[:, 0],
            'o', markersize=8, fillstyle='none', markeredgecolor='green', label='GT True Positives')

    ax.plot(true_positives_coords_pred[:, 1], true_positives_coords_pred[:, 0],
            'x', markersize=8, color='green', label='Pred True Positives')

    for i in range(len(true_positives_coords_gt)):
        gt_y, gt_x = true_positives_coords_gt[i]
        pred_y, pred_x = true_positives_coords_pred[i]

        dx = pred_x - gt_x
        dy = pred_y - gt_y

        head_width = 1.5
        head_length = 2.0
        ax.arrow(gt_x, gt_y, dx, dy,
                 head_width=head_width, head_length=head_length,
                 fc='lime', ec='lime',
                 length_includes_head=True,
                 alpha=0.7,
                 linewidth=0.8)


ax.set_facecolor('black')

ax.set_xlim(0, image_size - 1)
ax.set_ylim(image_size - 1, 0)
ax.set_aspect('equal', adjustable='box')
plt.grid(False)
ax.set_xticks([])  # Remove x-axis ticks
ax.set_yticks([])  # Remove y-axis ticks
plt.savefig('/home/tahmid/jupyter_work/chpt4_results/figures/thresholding_v5/mfi_0.20_results.png',bbox_inches ='tight',dpi=300)

plt.show()


TP = len(true_positives_coords_gt)
FN = len(false_negatives_coords)
FP = len(false_positives_coords)

precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1_score_val = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0


print("\n--- Segmentation Metrics ---")
print(f"True Positives (TP): {TP}")
print(f"False Positives (FP): {FP}")
print(f"False Negatives (FN): {FN}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score (Dice Coefficient): {f1_score_val:.4f}")
print(f"IoU (Jaccard Index): {iou:.4f}")
