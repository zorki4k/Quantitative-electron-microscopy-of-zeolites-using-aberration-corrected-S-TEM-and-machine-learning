ref = Image.open('/home/tahmid/jupyter_work/ref_stem_070125.png')

imgs_to_test = [f for f in os.listdir("/home/tahmid/jupyter_work/chpt4_results/kde_plots/pre_tl/sim/pure/imgs")]

imgs_to_test.sort()

imgs_to_test.sort(key=len)

l=0

for count_image, f in enumerate(imgs_to_test):
    image = Image.open(os.path.join("/home/tahmid/jupyter_work/chpt4_results/kde_plots/pre_tl/sim/pure/imgs", f))
    matched_image = match_histograms(np.array(image), np.array(ref), channel_axis = None)
    matched_image = Image.fromarray(matched_image)
    matched_image = bytescale(np.array(matched_image))
    matched_image = Image.fromarray(matched_image)
    net = UNet(n_channels=1, n_classes=3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to(device=device)
    state_dict = torch.load("/media/rob/hdd1/tahmid/master_folders/checkpoints/130625_stem_tl/checkpoint_epoch10.pth")
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]
        new_state_dict[name] = v

    mask_values = new_state_dict.pop('lues', [0, 1])

    net.load_state_dict(new_state_dict)
    mask = predict_img_orig(net=net, full_img=matched_image, device=device)
    classes = 3
    fig, ax = plt.subplots(1, 4, figsize=(15, 15))
    ax[0].set_title('Input image')
    print(f)
    ax[0].imshow(image, cmap='gray')
    ax[1].set_title('Mask BG')
    ax[2].set_title('Mask MEL')
    ax[3].set_title('Mask MFI')
    for i in range(classes):
        ax[i + 1].imshow(mask == i)
    plt.xticks([]), plt.yticks([])
    plt.show()
    mask1 = Image.fromarray(np.asarray(mask==1).astype(np.uint8)*255)
    mask1.save("ch1_%d.png" % l)
    mask2 = Image.fromarray(np.asarray(mask==2).astype(np.uint8)*255)
    mask2.save("ch2_%d.png" % l)
    shutil.move("ch2_%d.png" % l,
            "/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch1_mfi_pred/ch1_%d.png" % l)
    shutil.move("ch1_%d.png" % l,
            "/home/tahmid/jupyter_work/chpt4_results/kde_plots/post_tl/sim/pure/ch2_mel_pred/ch2_%d.png" % l)
    l +=1
    plt.clf()

