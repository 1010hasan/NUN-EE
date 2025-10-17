%%% Uses ADAM adaptive learning Method

close all; clear; 

%%%%%%-------------- Parameters -----------------------%%%%%%
N = 500;                % Number of points
L = 1000;               % Domain size (1000x1000 grid)
num_iterations = 1000;  % Total iterations
learning_rate = 0.03;   % Base learning rate (Adam scales it)
target_k = 0.1;         % Target low-k suppression range (k < 0.1)
softening_length = 0.1 * L / sqrt(N); 

%%%%%% Adam Hyperparameters (Tuned) %%%%%%
beta1 = 0.99;           % Higher momentum for persistent gradients
beta2 = 0.9;            % Lower beta2 to adapt variance faster
epsilon = 1e-7;         % Adjusted for stability
grad_clip_threshold = 1e2; % Clip large repulsive gradients

%%%%%% Initialize Particles %%%%%%
x_initial = L * rand(N, 1);     
y_initial = L * rand(N, 1);     
x = x_initial;                  
y = y_initial;                  

%%%%%% Precompute k-Space Grid %%%%%%
[ky_grid, kx_grid] = meshgrid(-L/2:L/2-1, -L/2:L/2-1);
kx_phys = (2 * pi / L) * kx_grid;  
ky_phys = (2 * pi / L) * ky_grid;
k_magnitude = sqrt(kx_phys.^2 + ky_phys.^2);

%%%%%% Plot Initial Pattern %%%%%%
figure;
scatter(x_initial, y_initial, 10, 'filled');
axis equal; xlim([0 L]); ylim([0 L]);
title('Unoptimized Initial Pattern');
xlabel('X'); ylabel('Y');
set(gca, 'Color', 'k');

%%%%%% Compute Initial S(k) %%%%%%
grid_initial = zeros(L, L);
x_idx_initial = mod(round(x_initial), L) + 1;
y_idx_initial = mod(round(y_initial), L) + 1;
for i = 1:N
    grid_initial(y_idx_initial(i), x_idx_initial(i)) = 1;
end
fft_pattern_initial = fftshift(fft2(grid_initial));
S_k_initial = abs(fft_pattern_initial).^2 / N^2;

%%%%%% Adam Initialization %%%%%%
m_x = zeros(N, 1);  
m_y = zeros(N, 1);  
v_x = zeros(N, 1);  
v_y = zeros(N, 1);  

%%%%%%-------------------------- Optimization Loop -------------------------%%%%%%
for iter = 1:num_iterations
    %%%%%% 1. Update Binary Grid %%%%%%
    grid = zeros(L, L);
    x_idx = mod(round(x), L) + 1;  
    y_idx = mod(round(y), L) + 1;
    for i = 1:N
        grid(y_idx(i), x_idx(i)) = 1;
    end
    
    %%%%%% 2. Compute Structure Factor %%%%%%
    fft_pattern = fftshift(fft2(grid));
    S_k = abs(fft_pattern).^2 / N^2;
    
    %%%%%% 3. Calculate Gradients %%%%%%
    grad_x = zeros(N, 1);
    grad_y = zeros(N, 1);
    
    %%% Repulsive Forces (With Gradient Clipping) %%%
    for i = 1:N
        for j = 1:N
            if i ~= j
                dx = x(i) - x(j);
                dy = y(i) - y(j);
                dx = dx - L * round(dx / L); 
                dy = dy - L * round(dy / L);
                dist_sq = dx^2 + dy^2 + softening_length^2;
                force = 1 / dist_sq;
                grad_x(i) = grad_x(i) + force * dx;
                grad_y(i) = grad_y(i) + force * dy;
            end
        end
    end
    % Clip large gradients from repulsive forces
    grad_x = sign(grad_x) .* min(abs(grad_x), grad_clip_threshold);
    grad_y = sign(grad_y) .* min(abs(grad_y), grad_clip_threshold);
    
    %%% Structure Factor Gradients (Normalized) %%%
    low_k_mask = (k_magnitude > 0) & (k_magnitude < target_k);
    [low_k_rows, low_k_cols] = find(low_k_mask);
    S_k_grad_x = zeros(N, 1);
    S_k_grad_y = zeros(N, 1);
    for idx = 1:length(low_k_rows)
        row = low_k_rows(idx);
        col = low_k_cols(idx);
        kx_val = kx_phys(row, col);
        ky_val = ky_phys(row, col);
        S_k_val = S_k(row, col);
        S_k_grad_x = S_k_grad_x - S_k_val * sin(kx_val * x);
        S_k_grad_y = S_k_grad_y - S_k_val * sin(ky_val * y);
    end
    % Normalize structure factor gradients
    S_k_grad_norm = sqrt(mean(S_k_grad_x.^2 + S_k_grad_y.^2)) + 1e-8;
    S_k_grad_x = S_k_grad_x / S_k_grad_norm;
    S_k_grad_y = S_k_grad_y / S_k_grad_norm;
    
    %%% Combine Gradients %%%
    grad_x_total = grad_x + S_k_grad_x;
    grad_y_total = grad_y + S_k_grad_y;
    
    %%%%%% 4. Adam Update Rule (Tuned) %%%%%%
    m_x = beta1 * m_x + (1 - beta1) * grad_x_total;
    m_y = beta1 * m_y + (1 - beta1) * grad_y_total;
    v_x = beta2 * v_x + (1 - beta2) * (grad_x_total.^2);
    v_y = beta2 * v_y + (1 - beta2) * (grad_y_total.^2);
    
    m_x_hat = m_x / (1 - beta1^iter);
    m_y_hat = m_y / (1 - beta1^iter);
    v_x_hat = v_x / (1 - beta2^iter);
    v_y_hat = v_y / (1 - beta2^iter);
    
    x = x + learning_rate * m_x_hat ./ (sqrt(v_x_hat) + epsilon);
    y = y + learning_rate * m_y_hat ./ (sqrt(v_y_hat) + epsilon);
    
    % Enforce periodic boundaries
    x = mod(x, L);
    y = mod(y, L);
    
     %%%%%% Progress Monitoring %%%%%%
    if mod(iter, 100) == 0
        fprintf('Iteration %d: Mean S(k=0) = %.4f\n', iter, mean(S_k(low_k_mask)));
    end

    if mod(iter, num_iterations) == 0 % Visualize every n iterations for efficiency        
    % Plot Fourier Grid for wavenumber magnitude
    figure;
    imagesc(k_magnitude);  % Use k_magnitude instead of k
    colormap('jet');
    axis equal;
    title(['Wavenumber Grid - Iteration ', num2str(iter)]);
    xlabel('kx'); ylabel('ky');
    colorbar;
    
    % Highlight the low k region or the targeted region
    figure;
    imagesc(low_k_mask);  % Use low_k_mask instead of k_target_mask
    colormap('cool');
    axis equal;
    title(['Low-k Mask - Iteration ', num2str(iter)]);
    xlabel('kx'); ylabel('ky');
    colorbar;
    end

if mod(iter, num_iterations/4) == 0 % Plots generated at different intervals of iteration   
    % Plot FFT Pattern 
    figure;
    imagesc(log(1 + abs(fft_pattern))); % Log scale for better dynamic range
    colormap('hot');
    axis equal;
    title(['FFT Pattern - Iteration ', num2str(iter)]);
    xlabel('kx'); ylabel('ky');
    colorbar;

    % Plot Binary Points Matrix
    figure;
    imagesc(grid);  % Use grid instead of points, or define points earlier if needed
    colormap('gray');
    axis equal;
    title(['Binary Points Matrix - Iteration ', num2str(iter)]);
    xlabel('Grid X'); ylabel('Grid Y');
    colorbar;

    % Plot the initial random points :
    figure;
    scatter(x, y, 20, 'r', 'filled'); 
    axis equal;
    xlim([0, L]); ylim([0, L]);
    title(['Initial Point Pattern - Unoptimized',num2str(iter)]);
    xlabel('x');
    ylabel('y');
    set(gca, 'Color', 'k'); 
end

end

%%%%%%----------- Final Visualization --------------%%%%%%

% Plot optimized pattern
figure;
scatter(x, y, 10, 'filled');
axis equal; xlim([0 L]); ylim([0 L]);
title('Optimized Hyperuniform Pattern');
xlabel('X'); ylabel('Y');
set(gca, 'Color', 'k');

% Function definition for compute_radial_Sk_2D:

function [k_bins, S_k_radial] = compute_radial_Sk_2D(k_magnitude, S_k)
    % Number of bins for radial averaging 
    num_bins = 50;
    k_min = 0.05;  % Avoid very low k values for stability
    k_max = max(k_magnitude(:));
    
    % Create logarithmically spaced bin edges and compute geometric mean for bin centers
    k_bin_edges = logspace(log10(k_min), log10(k_max), num_bins+1);
    k_bins = sqrt(k_bin_edges(1:end-1) .* k_bin_edges(2:end));
    
    % Flatten k_magnitude and S_k for binning
    k_flat = k_magnitude(:);
    S_flat = S_k(:);
    
    % Initialize S_k_radial array and counts
    S_k_radial = zeros(1, num_bins);
    counts = zeros(1, num_bins);
    
    % Bin the data manually
    for i = 1:length(k_flat)
        k_val = k_flat(i);
        % Find the appropriate bin for this k value
        bin_idx = find(k_val >= k_bin_edges(1:end-1) & k_val < k_bin_edges(2:end), 1);
        if ~isempty(bin_idx)
            S_k_radial(bin_idx) = S_k_radial(bin_idx) + S_flat(i);
            counts(bin_idx) = counts(bin_idx) + 1;
        end
    end
    
    % Average the S(k) values in each bin
    for b = 1:num_bins
        if counts(b) > 0
            S_k_radial(b) = S_k_radial(b) / counts(b);
        else
            S_k_radial(b) = NaN;
        end
    end
end