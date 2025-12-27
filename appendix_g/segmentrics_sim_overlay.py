# calculating segmetrics for sim images with overlay 

import math

pred_files_ch1 = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch1_mfi_pred")] # directory for pred masks per channel
ground_files_ch1 = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch1_mfi")] # directory for gt masks per channel
pred_files_ch2 = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch2_mel_pred")] # directory for pred masks per channel
ground_files_ch2 = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch2_mel")] # directory for gt masks per channel
test_files = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/pre_tl/sim/pure/imgs")]

#creating empty lists to place the gt and pred masks
test = []
pred_ch1 = []
ground_ch1 = []
pred_ch2 = []
ground_ch2 = []

#populating the lists ansd sorting

for f in test_files:
    test.append(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/pre_tl/sim/pure/imgs", f))

for f in pred_files_ch1:
    pred_ch1.append(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch1_mfi_pred", f))
    
for f in ground_files_ch1:
    ground_ch1.append(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch1_mfi", f))
    
for f in pred_files_ch2:
    pred_ch2.append(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch2_mel_pred", f))
    
for f in ground_files_ch2:
    ground_ch2.append(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch2_mel", f))

test.sort()
test.sort(key=len)
pred_ch1.sort()
pred_ch1.sort(key=len)
ground_ch1.sort()
ground_ch1.sort(key=len)
pred_ch2.sort()
pred_ch2.sort(key=len)
ground_ch2.sort()
ground_ch2.sort(key=len)

#define jaccard, iou, precision etc here
#then run the u metrics per pair and save the tp, fp, tn, fn 

tp_ch1 = []
fp_ch1 = []
tn_ch1 = []
fn_ch1 = []
jaccard_ch1 = []
iou_ch1 = []
randerror_ch1 = []
prec_ch1 = []
rec_ch1 = []
acc_ch1 = []
dice_ch1 = []
ch1_plots = []
ch2_plots = []

tp_ch2 = []
fp_ch2 = []
tn_ch2 = []
fn_ch2 = []
jaccard_ch2 = []
iou_ch2 = []
randerror_ch2 = []
prec_ch2 = []
rec_ch2 = []
acc_ch2 = []
dice_ch2 = []

#running segmetrics for lists 

index = 1000


for i in range(index):
    fig, ax = plt.subplots(1, 5, figsize=(15, 15))
    ax[0].set_title('Input image')
    ax[0].imshow(Image.open(test[i]), cmap = 'gray')
    ax[1].set_title('Pred MFI')
    ax[1].imshow(Image.open(pred_ch1[i]), cmap = 'gray')
    ax[2].set_title('Ground truth MFI')
    ax[2].imshow(Image.open(ground_ch1[i]), cmap = 'gray')
    ax[3].set_title('Pred MEL')
    ax[3].imshow(Image.open(pred_ch2[i]), cmap='gray')
    print(pred_ch2[i])
    ax[4].set_title('Ground truth MEL')
    ax[4].imshow(Image.open(ground_ch2[i]), cmap = 'gray')
    print(ground_ch2[i])
    plt.savefig('/home/tahmid/jupyter_work/chpt4_results/figures/post_tl/pure_all/pure_%s.png' % i, dpi=100)
    plt.show()
    
    results_ch1 = umetrix.calculate(
    np.asarray(Image.open(ground_ch1[i])),
    np.asarray(Image.open(pred_ch1[i])),
    strict=False,
    iou_threshold=0.4)
    results_ch1.plot()
    ch1_plots.append(results_ch1)

    tp_ch1.append(results_ch1.n_true_positives)
    fp_ch1.append(results_ch1.n_false_positives)
    tn_ch1.append(256**2 - results_ch1.n_true_positives - results_ch1.n_false_positives - results_ch1.n_false_negatives)
    fn_ch1.append(results_ch1.n_false_negatives)
    error, precision, recall = adapted_rand_error(np.asarray(Image.open(ground_ch1[i])), np.asarray(Image.open(pred_ch1[i])))
    randerror_ch1.append(error)
    prec_ch1.append(precision)
    rec_ch1.append(recall)
    acc_ch1.append(results_ch1.per_image_pixel_identity)
    try:
        dice_ch1.append(2*results_ch1.n_true_positives/(2*results_ch1.n_true_positives + results_ch1.n_false_positives + results_ch1.n_false_negatives))
    except ZeroDivisionError:
        pass
    try:
        if math.isnan(results_ch1.results.Jaccard) == False:
            jaccard_ch1.append(results_ch1.results.Jaccard)
        else:
            pass
    except ZeroDivisionError:
        pass 
    try:
        if math.isnan(results_ch1.results.IoU) == False:
            iou_ch1.append(results_ch1.results.IoU)
        else:
            pass
    except ZeroDivisionError:
        pass
    
    results_ch2 = umetrix.calculate(
    np.asarray(Image.open(ground_ch2[i])),
    np.asarray(Image.open(pred_ch2[i])),
    strict=False,
    iou_threshold=0.4)
    results_ch2.plot()
    ch2_plots.append(results_ch2)
    tp_ch2.append(results_ch2.n_true_positives)
    fp_ch2.append(results_ch2.n_false_positives)
    tn_ch2.append(256**2 - results_ch2.n_true_positives - results_ch2.n_false_positives - results_ch2.n_false_negatives)
    fn_ch2.append(results_ch2.n_false_negatives)
    error, precision, recall = adapted_rand_error(np.asarray(Image.open(ground_ch2[i])), np.asarray(Image.open(pred_ch2[i])))
    randerror_ch2.append(error)
    prec_ch2.append(precision)
    rec_ch2.append(recall)
    acc_ch2.append(results_ch2.per_image_pixel_identity)
    try:
        dice_ch2.append(2*results_ch2.n_true_positives/(2*results_ch2.n_true_positives + results_ch2.n_false_positives + results_ch2.n_false_negatives))
    except ZeroDivisionError:
        pass
    try:
        if math.isnan(results_ch2.results.Jaccard) == False:
            jaccard_ch2.append(results_ch2.results.Jaccard)
        else:
            pass
    except ZeroDivisionError:
        pass
    try:
        if math.isnan(results_ch2.results.IoU) == False:
            iou_ch2.append(results_ch2.results.IoU)
        else:
            pass
    except ZeroDivisionError:
        pass
    
    try:
        print("ch1 results:", results_ch1.results)
    except ZeroDivisionError:
        pass
    try:
        print("ch2 results:", results_ch2.results)
    except ZeroDivisionError:
        pass

    
print("ch1 Jaccard:", "mean =", np.mean(jaccard_ch1), "std = ", np.std(jaccard_ch1))
print("ch1 IoU:", "mean =", np.mean(iou_ch1), "std = ", np.std(iou_ch1))
print("ch1 accuracy:", "mean =", np.mean(acc_ch1), "std = ", np.std(acc_ch1))
print("ch1 DICE:", "mean =", np.mean(dice_ch1), "std = ", np.std(dice_ch1))
print("ch1 precision:", "mean =", np.nanmean(prec_ch1), "std = ", np.nanstd(prec_ch1))
print("ch1 recall:", "mean =", np.nanmean(rec_ch1), "std = ", np.nanstd(rec_ch1))
print("ch1 randerror:", "mean =", np.nanmean(randerror_ch1), "std = ", np.nanstd(randerror_ch1))
print("ch2 Jaccard:", "mean =", np.mean(jaccard_ch2), "std = ", np.std(jaccard_ch2))
print("ch2 IoU:", "mean =", np.mean(iou_ch2), "std = ", np.std(iou_ch2))
print("ch2 accuracy:", "mean =", np.mean(acc_ch2), "std = ", np.std(acc_ch2))
print("ch2 DICE:", "mean =", np.mean(dice_ch2), "std = ", np.std(dice_ch2))
print("ch2 precision:", "mean =", np.nanmean(prec_ch2), "std = ", np.nanstd(prec_ch2))
print("ch2 recall:", "mean =", np.nanmean(rec_ch2), "std = ", np.nanstd(rec_ch2))
print("ch2 randerror:", "mean =", np.nanmean(randerror_ch2), "std = ", np.nanstd(randerror_ch2))

