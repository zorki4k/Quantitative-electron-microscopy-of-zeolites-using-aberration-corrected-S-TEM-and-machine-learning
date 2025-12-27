
unique_mfi, counts_mel = np.unique(np.asarray(mask2), return_counts=True)
dict(zip(unique, counts))

unique_mel, counts_mel = np.unique(np.asarray(mask1), return_counts=True)
dict(zip(unique, counts))

