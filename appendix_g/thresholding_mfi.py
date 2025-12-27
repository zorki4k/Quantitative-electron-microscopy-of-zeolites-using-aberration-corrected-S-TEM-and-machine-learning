# thresholding script, mfi

mfi = Image.open("/home/tahmid/Downloads/trung_zsm5_png_patchified/haadf/trungtest_1_5_4.png")
mfi = np.asarray(mfi)
mfi = (mfi-np.min(mfi))/(np.max(mfi)-np.min(mfi)) 

image_size = 255

threshold = 0.20

mask = np.copy(mfi)

mask[np.where(mask >= threshold)] = 1
mask[np.where(mask <  threshold)] = 0

plt.figure(figsize=(10, 10))
ax = plt.gca()
ax.set_xlim(0, image_size - 1)
ax.set_ylim(image_size - 1, 0)
ax.set_aspect('equal', adjustable='box')
plt.grid(False)
ax.set_xticks([])  
ax.set_yticks([])  
plt.imshow(mask, cmap='gray')

ax.set_xticks([]) 
ax.set_yticks([]) 
ax.set_aspect('equal')
plt.imshow(mfi, cmap='gray')

