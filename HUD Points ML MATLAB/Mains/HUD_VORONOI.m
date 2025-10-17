
%%%%%% Parameters 
N = 500;                % Number of particles 
L = 100;                % Physical domain size - for a cube
num_iterations = 200;   % Number of iterations for optimization
learning_rate = 0.05;   % Learning rate - will make adaptive later to improve convergence
target_k = 0.1;         % Target wavevector for low-k suppression
softening_length = 0.1 * L / (N^(1/3)); % 3D softening parameter

%%% Initialize 3D Particles 
x_initial = L * rand(N, 1);     
y_initial = L * rand(N, 1);
z_initial = L * rand(N, 1);
x = x_initial; y = y_initial; z = z_initial;

%%% Precompute 3D k-Space Grid 
% Create a 3D grid of wavevectors (for structure factor and low-k force)
[kx_grid, ky_grid, kz_grid] = meshgrid(...
    (-L/2:L/2-1)*(2*pi/L),...
    (-L/2:L/2-1)*(2*pi/L),...
    (-L/2:L/2-1)*(2*pi/L));
k_magnitude = sqrt(kx_grid.^2 + ky_grid.^2 + kz_grid.^2);

%%% Plot Initial 3D Pattern 
figure;
scatter3(x_initial, y_initial, z_initial, 20, 'filled');
axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
title('Unoptimized Initial Pattern');
xlabel('X'); ylabel('Y'); zlabel('Z');
set(gca, 'Color', 'w');

%%% Compute Initial S(k) 
% Create a binary grid from the initial point positions
grid_initial = zeros(L, L, L);
x_idx = mod(round(x_initial), L) + 1;
y_idx = mod(round(y_initial), L) + 1;
z_idx = mod(round(z_initial), L) + 1;
for i = 1:N
    grid_initial(y_idx(i), x_idx(i), z_idx(i)) = 1;
end
fft_pattern_initial = fftshift(fftn(grid_initial));
S_k_initial = abs(fft_pattern_initial).^2 / N^2;

%%% 3D Optimization Loop 
for iter = 1:num_iterations
    % step 1 - Update 3D Binary Grid from current particle positions
    grid = zeros(L, L, L);
    x_idx = mod(round(x), L) + 1;
    y_idx = mod(round(y), L) + 1;
    z_idx = mod(round(z), L) + 1;
    for i = 1:N
        grid(y_idx(i), x_idx(i), z_idx(i)) = 1;
    end
    
    % ste 2 - Compute 3D Structure Factor S(k)
    fft_pattern = fftshift(fftn(grid));
    S_k = abs(fft_pattern).^2 / N^2;
    
    % step 3 - Calculate 3D Gradients from pairwise repulsive forces
    grad_x = zeros(N, 1); 
    grad_y = zeros(N, 1); 
    grad_z = zeros(N, 1);
    for i = 1:N
        for j = 1:N
            if i ~= j
                dx = x(i) - x(j);
                dy = y(i) - y(j);
                dz = z(i) - z(j);
                % Apply periodic boundary corrections
                dx = dx - L * round(dx/L);
                dy = dy - L * round(dy/L);
                dz = dz - L * round(dz/L);
                dist_sq = dx^2 + dy^2 + dz^2 + softening_length^2;
                force = 1 / dist_sq;
                grad_x(i) = grad_x(i) + force * dx;
                grad_y(i) = grad_y(i) + force * dy;
                grad_z(i) = grad_z(i) + force * dz;
            end
        end
    end
    
    % step 4 - Low-k Suppression
    low_k_mask = (k_magnitude > 0) & (k_magnitude < target_k);
    [low_k_y, low_k_x, low_k_z] = ind2sub(size(low_k_mask), find(low_k_mask));
    for idx = 1:length(low_k_x)
        kx_val = kx_grid(low_k_y(idx), low_k_x(idx), low_k_z(idx));
        ky_val = ky_grid(low_k_y(idx), low_k_x(idx), low_k_z(idx));
        kz_val = kz_grid(low_k_y(idx), low_k_x(idx), low_k_z(idx));
        S_k_val = S_k(low_k_y(idx), low_k_x(idx), low_k_z(idx));
        
        % Apply sinusoidal corrections
        grad_x = grad_x - learning_rate * S_k_val * sin(kx_val * x);
        grad_ = grad_y - learning_rate * S_k_val * sin(ky_val * y);
        grad_z = grad_z - learning_rate * S_k_val * sin(kz_val * z);
    end
    
    % step 5 - Update 3D Positions (with periodic boundaries)
    x = mod(x + learning_rate * grad_x, L);
    y = mod(y + learning_rate * grad_y, L);
    z = mod(z + learning_rate * grad_z, L);
    
    % Progress monitoring & intermediate visualization
    if mod(iter, 50) == 0
        current_Sk = mean(S_k(low_k_mask));
        fprintf('Iteration %d: Mean S(k=0) = %.4f\n', iter, current_Sk)
    end
    figure(100);
    scatter3(x, y, z, 20,'r', 'filled');
    axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
    title(['Point Distribution at iteration: ', num2str(iter)]);
    set(gcf, 'Color', [0.8,0.8,0.8]);           
    ax = gca;
    grid on;                     
    ax.GridAlpha = 1;            
    ax.GridColor = [0 0 0];
    drawnow;

end

%%% Final Visualization via Voronoi Diagram-
points = [x, y, z];

% Compute Voronoi tessellation.
[V, C] = voronoin(points);

figure;
hold on;
% Loop over each cell and plot if it is fully finite
for i = 1:length(C)
    if all(C{i} ~= 1)
        cell_vertices = V(C{i}, :);
        % Use convex hull to improve visualization of the cell
        try
            K = convhull(cell_vertices);
            patch('Faces', K, 'Vertices', cell_vertices, ...
                  'FaceColor', rand(1,3), 'FaceAlpha', 0.5, 'EdgeColor', 'none');
        catch
            % Skip stupid invalid cells
        end
    end
end
% Overplot particle positions
scatter3(points(:,1), points(:,2), points(:,3), 1, 'k', 'filled'); 
axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
title('Voronoi Diagram of Optimized 3D Hyperuniform Pattern');
xlabel('X'); ylabel('Y'); zlabel('Z');
view(3);
hold off;

%%% 3D Structure Factor vs k Plot
% Compute radial averages for the initial and final structure factors
[k_bins_initial, S_initial_radial] = compute_radial_Sk_3D(k_magnitude, S_k_initial);
[k_bins_final, S_final_radial]     = compute_radial_Sk_3D(k_magnitude, S_k);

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
title('3D Structure Factor Verification');
legend('Initial', 'Optimized', 'Ideal Gas (S=1)', 'Location', 'northeast');
grid on;
set(gca, 'XScale', 'log', 'YScale', 'log');
xlim([min(k_bins_initial_valid), max(k_bins_initial_valid)]);

% Function definition of compute_radial_Sk_3D:

function [k_bins, S_k_radial] = compute_radial_Sk_3D(k_magnitude, S_k)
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
    
    % Initialize S_k_radial array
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
