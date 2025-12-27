clear all ; clc;

delete(gcp('nocreate'))

parpool('Processes', 18);

lambda = 0.019687;

gpu = 1; % set gpu to usehere

folder_name = '/media/tahmid/c897db56-4726-456d-8cfc-07e4cc4c313c/datafromarc/testing_images/fixmfi/mat' % input the name of the master folder here
batch_folders = fullfile(folder_name);
theFolders = dir(batch_folders);

mask_dir_ch1 = "/media/tahmid/c897db56-4726-456d-8cfc-07e4cc4c313c/datafromarc/testing_images/fixmfi/mask_training_d";
mask_dir_ch2 = "/media/tahmid/c897db56-4726-456d-8cfc-07e4cc4c313c/datafromarc/testing_images/fixmfi/mask_training_nd";
original_training_dir = "/media/tahmid/c897db56-4726-456d-8cfc-07e4cc4c313c/datafromarc/testing_images/fixmfi/original_training";


for i = 1 : length(theFolders)

    baseFolderName = theFolders(i).name;
    fullFolderName = fullfile(theFolders(i).folder, baseFolderName)
    
    cd(fullFolderName)
    pentasil_mat_files = fullfile('pentasil_*.mat'); 
    theFiles = dir(pentasil_mat_files);
    
    for k = 1 : length(theFiles)
        baseFileName = theFiles(k).name;
        fullFileName = fullfile(theFiles(k).folder, baseFileName);

        c_12 = normrnd(50, 100); % A
        c_21 = normrnd(250, 100); % A
        c_23 = normrnd(250, 100); % A
        c_50 = 0.2;% in mm, dummy value for now
        c_30 = normrnd(-2.88*((lambda*1e-7)*(c_50)^2)^(1/3), 0.0005); % in mm 
        c_10 = normrnd(1.56*((c_50*1e7)*(lambda)^2)^(1/3), 0.1); % in A
        c_32 = normrnd(10000, 5000); % A
        c_34 = normrnd(10000, 5000); % A
        c_41 = normrnd(55000, 200); % A
        c_43 = normrnd(30000, 140); % A
        c_45 = normrnd(23000, 100); % A
        c_56 = normrnd(1e7, 2e4); % A
        
        phi_12 = randsample(linspace(-360, 360, 721), 1);
        phi_21 = randsample(linspace(-360, 360, 721), 1);
        phi_23 = randsample(linspace(-360, 360, 721), 1);
        phi_32 = randsample(linspace(-360, 360, 721), 1);
        phi_34 = randsample(linspace(-360, 360, 721), 1);
        phi_41 = randsample(linspace(-360, 360, 721), 1);
        phi_43 = randsample(linspace(-360, 360, 721), 1);
        phi_45 = randsample(linspace(-360, 360, 721), 1);
        phi_56 = randsample(linspace(-360, 360, 721), 1);
        
        n = 1;
        scherzer_c10 = -sqrt((2*n-0.5)*c_30*lambda*1e7)+200; % calculates the scherzer defocus

        input_multislice = multem_default_values();  
        model_name = dir(fullFileName); 
        base_string = model_name.name % addition
        load(model_name.name);

        num = sscanf(base_string, 'pentasil_%d_%d_%d_%s.mat'); % change if required

        %size of the simulation box
        spec_lx = num(1, 1)+randsample(linspace(0, 50, 51), 1); %adds vaccuum
        spec_ly = num(2, 1)+randsample(linspace(0, 50, 51), 1); %adds vaccuum
        spec_lz = num(3, 1);
        


        spec_atoms(:, 2:4) = spec_atoms(:, 2:4) - mean(spec_atoms(:, 2:4)) + double([spec_lx/2, spec_ly/2, 0.]);
        
        defect_coords = [];
        non_defect_coords = [];

        parfor i = 1:length(spec_atoms)
             if spec_atoms(i, 9) == 0 && spec_atoms(i, 1) == 14 
                defect_coords = [defect_coords; spec_atoms(i, 1:9)]; 
             elseif spec_atoms(i, 9) == 1 && spec_atoms(i, 1) == 14
                non_defect_coords = [non_defect_coords; spec_atoms(i, 1:9)];
             end
        end
        
       
        %%%%%%%%%%%%%% Setting up crystal/box %%%%%%%%%%%%%%%%%
        input_multislice.spec_atoms = spec_atoms; %setting simulation crystal
        input_multislice.spec_lx = spec_lx; %setting simulation box lx
        input_multislice.spec_ly = spec_ly; %setting simulation box ly
        input_multislice.spec_lz = spec_lz; %setting simulation box lz
        input_multislice.spec_dz = 2; %setting slice thickness (Å)

        %%%%%%%%%%%%%% Setting up system %%%%%%%%%%%%%%%%%
        system_conf.precision = 1;                                
        system_conf.device = 2;                              
        system_conf.cpu_nthread = 36; 
        system_conf.gpu_device = gpu; % 0 or 1 for dual GPU setup
        
        %%%%%%%%%%%%%% Electron-Specimen interaction model %%%%%%%%%%%%%%%%%
        input_multislice.simulation_type = 32; % HRTEM
        input_multislice.interaction_model = 1; % sets to multislice
        input_multislice.potential_type = 6; % uses Lobato potential
        input_multislice.potential_slicing = 2; % ePS_Planes = 1, ePS_dz_Proj = 2, ePS_dz_Sub = 3, ePS_Auto = 4 
        
        %%%%%%%%% zero defocus reference both lenses %%%%%%%%%%%%
        input_multislice.cond_lens_zero_defocus_type = 1; % eZDT_First = 1, eZDT_User_Define = 2
        input_multislice.cond_lens_zero_defocus_plane = spec_lz/2; % It will be only used if cond_lens_zero_defocus_type = eZDT_User_Define
        input_multislice.obj_lens_zero_defocus_type = 1;   % eZDT_First = 1, eZDT_User_Define = 2
        input_multislice.obj_lens_zero_defocus_plane = spec_lz/2;
        
        %%%%%%%%%%%%%%% Electron-Phonon interaction model %%%%%%%%%%%%%%%%%%
        input_multislice.pn_model = 3;  % ePM_Still_Atom = 1, ePM_Absorptive = 2, ePM_Frozen_Phonon = 3
        input_multislice.pn_coh_contrib = 0; % 1: true, 0:false
        input_multislice.pn_single_conf = 0;  % 1: true, 0:false (extract single configuration)
        input_multislice.pn_nconf = 10; % true: specific phonon configuration, false: number of frozen phonon configurations
        input_multislice.pn_dim = 110;  % phonon dimensions (xyz)
        input_multislice.pn_seed = 300183;  
        
        %%%%%%%%%%%%%%%%%%%%%%%%%%% Incident wave %%%%%%%%%%%%%%%%%%%%%%%%%%
        input_multislice.iw_type = 4; % 1: Plane_Wave, 2: Convergent_wave, 3:User_Define, 4: auto
        input_multislice.iw_psi = 0; % User define incident wave. It will be only used if User_Define=3
        input_multislice.iw_x = 0.0; % x position 
        input_multislice.iw_y = 0.0; % y position

        %%%%%%%%%%%%%%%%%%%%%% Specimen thickness %%%%%%%%%%%%%%%%%%%%%%%%%%
        input_multislice.thick_type = 2; % eTT_Whole_Spec = 1, eTT_Through_Thick = 2, eTT_Through_Slices = 3
        input_multislice.thick = c:c:1000; % 1000 indicates the max thickness MULTEM works with
  
        %%%%%%%%%%%%%%%%%%%%%% x-y sampling %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
      
        sr = unifrnd(0.2, 0.4);
        input_multislice.nx = spec_lx/sr;%cam*sf%sf*spec_lx; % number of pixels in x direction
        input_multislice.ny = spec_ly/sr;
        %cam%sf*spec_ly; % number of pixels in y direction
        input_multislice.bwl = 0; % Band-width limit, 1: true, 0:false
        
        %%%%%%%%%%%%%%%%%%%% Microscope parameters %%%%%%%%%%%%%%%%%%%%%%%%%%
        input_multislice.E_0 = 300;  % Acceleration Voltage (keV)
        input_multislice.theta = 0;  % Tilt ilumination (theta)
        input_multislice.phi = 0;   % Tilt illumiantion (phi)  

        %%%%%%%%%%%%%%%%%%%%%% Illumination model %%%%%%%%%%%%%%%%%%%%%%%%%%
        input_multislice.illumination_model = 2;  % 1: coherent mode, 2: Partial coherent mode, 3: transmission cross coefficient, 4: Numerical integration
        input_multislice.temporal_spatial_incoh = 1; % 1: Temporal and Spatial, 2: Temporal, 3: Spatial  
        
        %%%%%%%%%%%%%% source spread function both lenses %%%%%%%%%%%%%%%%%%
        % ssf sigma coresponds to beam divergence
        input_multislice.cond_lens_ssf_sigma = 0.0072; % standard deviation: For parallel ilumination(Å^-1); otherwise (Å)
        input_multislice.cond_lens_ssf_npoints = 8; % # of integration points. It will be only used if illumination_model=4
        ssf_sigma = il_mrad_2_sigma(input_multislice.E_0, 0.02);  % mrad to standard deviation
        input_multislice.obj_lens_ssf_sigma = ssf_sigma;  % standard deviation: For parallel ilumination(Å^-1); otherwise (Å)
        input_multislice.obj_lens_ssf_npoints = 4; 
        
        %%%%%%%%%%%%%% defocus spread both lenses function %%%%%%%%%%%%%%%%%
        input_multislice.cond_lens_dsf_sigma = 32;  % standard deviation (Å)
        input_multislice.cond_lens_dsf_npoints  = 10;   % # of integration points. It will be only used if illumination_model=4
        dsf_sigma = il_iehwgd_2_sigma(32); % from defocus spread to standard deviation
        input_multislice.obj_lens_dsf_sigma = dsf_sigma;   % standard deviation (Å)
        input_multislice.obj_lens_dsf_npoints = 5;

        %obj lens aberrations to set/fix
        input_multislice.obj_lens_m = 0 % Vortex momentum
        input_multislice.obj_lens_c_10 = c_10; % Defocus (Å) - divide by 10 for nm
        input_multislice.obj_lens_c_30 = c_30; % Third order spherical aberration (mm)
        input_multislice.obj_lens_c_50 = c_30%c_50 % Fifth order spherical aberration (mm)
        input_multislice.obj_lens_c_21 = c_21;
        input_multislice.obj_lens_c_32 = c_32;
        input_multislice.obj_lens_c_12 = c_12; % Twofold astigmatism (Å)
        input_multislice.obj_lens_c_34 = c_34;
        input_multislice.obj_lens_c_41 = c_41;
        input_multislice.obj_lens_c_43 = c_43;
        input_multislice.obj_lens_c_45 = c_45;
        input_multislice.obj_lens_c_56 = c_56;
        
        input_multislice.obj_lens_phi_12 = phi_12 % Azimuthal angle of the twofold astigmatism (º)
        input_multislice.obj_lens_phi_21 = phi_21; % Threefold astigmatism (Å)
        input_multislice.obj_lens_phi_23 = phi_23; 
        input_multislice.obj_lens_phi_32 = phi_32; 
        input_multislice.obj_lens_phi_34 = phi_34; 
        input_multislice.obj_lens_phi_41 = phi_41; 
        input_multislice.obj_lens_phi_43 = phi_43;
        input_multislice.obj_lens_phi_45 = phi_45; 
        input_multislice.obj_lens_phi_56 = phi_56; 
        
        % Azimuthal angle of the threefold astigmatism (º)
        input_multislice.cond_lens_inner_aper_ang = 0.0;
        input_multislice.cond_lens_outer_aper_ang = 33.6;
        


        
        clear il_MULTEM;
        
        tic;
        output_multislice = il_MULTEM(system_conf, input_multislice); 
        toc;
        
       
        
        
        orig_im = single(output_multislice.data.m2psi_tot);
        background = single(ones(size(orig_im)));
        background = background * randsample(linspace(100, 1000, 901), 1); %+ beam_profile;
        background = background/max(background(:));
        
        im = orig_im * randsample(linspace(100, 1000, 901), 1) + background;
        im = im/max(im(:));
        im = im / mean(im(:)) * mean(orig_im(:));
        im = add_pepper_noise(im, randsample(linspace(0, 0.05, 101),1));
        
        im = rescale(im);
        
        factor = lognrnd(9.3116, 0.78); % post-stem calcs for dose
        im = imnoise(im/factor, 'poisson')*factor;
        
       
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

        filename_traindata_original = sprintf("traindata_%d_original.png", k-1);
        filename_traindata_mask_ndc = sprintf("traindata_%d_mask_ndc.png", k-1);
        filename_traindata_mask_dc = sprintf("traindata_%d_mask_dc.png", k-1);

        
        dx = input_multislice.spec_lx/input_multislice.nx;
        dy = input_multislice.spec_ly/input_multislice.ny;
        defect_x = 1/dx;
        defect_y = 1/dy;
        mask = im;
        mask(:, :) = 0;
        
        mask_diameter = 0.1/sr;
                     
         if isempty(defect_coords) == 0
             dcx = defect_coords(:, 2)*defect_x + zeros(length(defect_coords), 1)+1;
             dcy = defect_coords(:, 3)*defect_y + zeros(length(defect_coords), 1)+1;
             mask_dc = insertShape(mask, 'FilledCircle', [dcx(:), dcy(:), zeros(length(dcx), 1)+5*mask_diameter], 'Color', 'w');
         end
        
       
        if isempty(non_defect_coords) == 0
            ndcx = non_defect_coords(:, 2)*defect_x + zeros(length(non_defect_coords), 1)+1;
            ndcy = non_defect_coords(:, 3)*defect_y + zeros(length(non_defect_coords), 1)+1;
            mask_ndc = insertShape(mask, 'FilledCircle', [ndcx(:), ndcy(:), zeros(length(ndcx), 1)+5*mask_diameter], 'Color', 'w');
        end
        
        
        
        mask_ndc = rgb2gray(mask_ndc);
        mask_ndc = single(imbinarize(mask_ndc));
        mask_dc = rgb2gray(mask_dc);
        mask_dc = single(imbinarize(mask_dc));
        
        imwrite(mask_ndc, filename_traindata_mask_ndc);
        imwrite(mask_dc, filename_traindata_mask_dc);
        imwrite(imr, filename_traindata_original);
        movefile(filename_traindata_mask_ndc, mask_dir_ch2);
        movefile(filename_traindata_mask_dc, mask_dir_ch1);%dir for output mask
        movefile(filename_traindata_original, original_training_dir);
      

     end
    
    cd ../
end    
    
    
