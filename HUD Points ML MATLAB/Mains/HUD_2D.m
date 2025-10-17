close all; 

%%%%%%-------------- Parameters -----------------------%%%%%%
N = 500;                % Number of points
L = 1000;               % Domain size (1000x1000 grid)
num_iterations = 4000;  % Total iterations
learning_rate = 0.1;    % Learning rate
target_k = 0.1;         % Target low-k suppression range (k < 0.1)
softening_length = 0.1 * L / sqrt(N); % Softening to prevent divergence

%%%%%% Initialize Particles %%%%%%
x_initial = L * rand(N, 1);     % Initial X-coordinates
y_initial = L * rand(N, 1);     % Initial Y-coordinates
x = x_initial;                  % Working X-coordinates
y = y_initial;                  % Working Y-coordinates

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
% Create initial binary grid
grid_initial = zeros(L, L);
x_idx_initial = mod(round(x_initial), L) + 1;
y_idx_initial = mod(round(y_initial), L) + 1;
for i = 1:N
    grid_initial(y_idx_initial(i), x_idx_initial(i)) = 1;
end

% Compute initial structure factor
fft_pattern_initial = fftshift(fft2(grid_initial));
S_k_initial = abs(fft_pattern_initial).^2 / N^2;

%%%%%%-------------------------- Optimization Loop -------------------------%%%%%%
for iter = 1:num_iterations
    %%%%%% Update Binary Grid %%%%%%
    grid = zeros(L, L);
    x_idx = mod(round(x), L) + 1;  
    y_idx = mod(round(y), L) + 1;
    for i = 1:N
        grid(y_idx(i), x_idx(i)) = 1;
    end
    
    %%%%%%  Compute Structure Factor %%%%%%
    fft_pattern = fftshift(fft2(grid));
    S_k = abs(fft_pattern).^2 / N^2;
    
    %%%%%%  Calculate Gradients %%%%%%
    grad_x = zeros(N, 1);
    grad_y = zeros(N, 1);
    
    %%% Repulsive Forces %%%
    for i = 1:N
        for j = 1:N
            if i ~= j
                dx = x(i) - x(j);
                dy = y(i) - y(j);
                dx = dx - L * round(dx / L); % Periodic correction
                dy = dy - L * round(dy / L);
                dist_sq = dx^2 + dy^2 + softening_length^2;
                force = 1 / dist_sq;
                grad_x(i) = grad_x(i) + force * dx;
                grad_y(i) = grad_y(i) + force * dy;
            end
        end
    end
    
    %%% Low-k Suppression %%%
    low_k_mask = (k_magnitude > 0) & (k_magnitude < target_k);
    [low_k_rows, low_k_cols] = find(low_k_mask);
    for idx = 1:length(low_k_rows)
        row = low_k_rows(idx);
        col = low_k_cols(idx);
        kx_val = kx_phys(row, col);
        ky_val = ky_phys(row, col);
        S_k_val = S_k(row, col);
        grad_x = grad_x - learning_rate * S_k_val * sin(kx_val * x);
        grad_y = grad_y - learning_rate * S_k_val * sin(ky_val * y);
    end
    
    %%%%%%  Update Positions %%%%%%
    x = x + learning_rate * grad_x;
    y = y + learning_rate * grad_y;
    x = mod(x, L);  % Periodic boundaries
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
    title(['FFT Pattern - Iteration No.  ', num2str(iter)]);
    xlabel('kx'); ylabel('ky');
    colorbar;
end

    % Plot the points at every iteration:
    figure(1000);
    scatter(x, y, 20, 'r', 'filled'); 
    axis equal;
    xlim([0, L]); ylim([0, L]);
    title(['Initial Point Pattern - Iteration No. ',num2str(iter)]);
    xlabel('x');
    ylabel('y');
    % Set the figure and axes background to a greyish color
end

%%%%%%----------- Final Visualization --------------%%%%%%

% Plot optimized pattern
figure;
scatter(x, y, 10, 'filled');
axis equal; xlim([0 L]); ylim([0 L]);
title('Optimized Hyperuniform Pattern');
xlabel('X'); ylabel('Y');


%%%%%%----------- 2D Structure Factor vs k Plot -------------%%%%%%
% Compute radial averages for the initial and final structure factors using the 2D function
[k_bins_initial, S_initial_radial] = compute_radial_Sk_2D(k_magnitude, S_k_initial);
[k_bins_final, S_final_radial]     = compute_radial_Sk_2D(k_magnitude, S_k);

% Remove invalid (NaN, Inf, or non-positive) points from the initial data
valid_initial = ~isnan(S_initial_radial) & ~isinf(S_initial_radial) & (S_initial_radial > 0) & (k_bins_initial > 0);
k_bins_initial_valid = k_bins_initial(valid_initial);
S_initial_radial_valid = S_initial_radial(valid_initial);

% Remove invalid (NaN, Inf, or non-positive) points from the final data
valid_final = ~isnan(S_final_radial) & ~isinf(S_final_radial) & (S_final_radial > 0) & (k_bins_initial > 0);
k_bins_final_valid = k_bins_initial(valid_final);  % k bins are the same for both sets
S_final_radial_valid = S_final_radial(valid_final);

% Plot on a log-log scale
figure;
loglog(k_bins_initial_valid, S_initial_radial_valid, 'b-', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
loglog(k_bins_final_valid, S_final_radial_valid, 'r-', 'LineWidth', 1.5, 'MarkerSize', 6);

% Plot a reference line at S(k) = 1
ref_k = [min(k_bins_initial_valid), max(k_bins_initial_valid)];
loglog(ref_k, [1, 1], 'k--', 'LineWidth', 1);

xlabel('Wavevector k');
ylabel('S(k)');
title('2D Structure Factor Verification');
legend('Initial', 'Optimized', 'Ideal Gas (S=1)', 'Location', 'northeast');
grid on;
set(gca, 'XScale', 'log', 'YScale', 'log');
xlim([min(k_bins_initial_valid), max(k_bins_initial_valid)]);


% Local Function for compute_radial_Sk_2D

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