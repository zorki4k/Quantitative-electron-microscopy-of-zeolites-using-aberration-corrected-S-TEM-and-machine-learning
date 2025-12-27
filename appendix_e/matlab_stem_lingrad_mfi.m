addpath(genpath('/home/spet5347/MIMT'))

folder_name = '/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mfi/matlab' % input the name of the master folder here
save_folder = '/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mfi/matlab2'
batch_folders = fullfile(folder_name);
theFolders = dir(batch_folders);


for i = 1 : length(theFolders)
    baseFolderName = theFolders(i).name;
    fullFolderName = fullfile(theFolders(i).folder, baseFolderName)    
    cd(fullFolderName)
    batchmfi_files = fullfile('batchmfi_*.png'); 
    theFiles = dir(batchmfi_files);
    
    for k = 1 : length(theFiles)
        baseFileName = theFiles(k).name
        im = imread(baseFileName)
        prob_grad = rand;
        imr = rescale(im);
        if prob_grad < 0.3
            lin = randi(8);
            grad_list = ["invert", "softinvert", "softease", "cosine", "ease", "waves", "linear"];
            grad_type = randsample(grad_list, 1);

            if lin == 1
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [0 0;1 1], [60;180], grad_type)));
            elseif lin == 2
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [0 0;1 1], [180;60], grad_type)));
            elseif lin == 3
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [0.5 0;0.5 1], [60;255], grad_type)));
            elseif lin == 4
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [0.5 0;0.5 1], [255;0], grad_type)));
            elseif lin == 5
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [1 0;0 1], [0;255], grad_type)));
            elseif lin == 6
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [1 0;0 1], [255;0], grad_type)));
            elseif lin == 7
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [1 0.5;0 0.5], [0;255], grad_type)));
            elseif lin == 8
                lingrad_gradient = rescale(single(lingrad([size(im, 1), size(im, 2)], [1 0.5;0 0.5], [255;0], grad_type)));
            end

            imr = imblend(lingrad_gradient, imr, 1, 'suauburn');

        end

        imwrite(imr, sprintf("/data/oums-mats-zeolite-ml/spet5347/stem_sims_v3/batch_mfi/matlab2/%s", baseFileName))
    end
end
    
