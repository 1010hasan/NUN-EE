close all

%%%%%% Generating the HUD pattern %%%%%%

% -----------------------Setup----------------------- %
N = 500;                 % Number of points
L = 1000;                % Domain size
num_iterations = 1000;    % Increased number of iterations for better convergence
learning_rate = 0.1;     % Step size for position adjustments
target_k = 0.1;          % Target low-k suppression range

% Step 1: Initialize random points in 2D domain
x = L * rand(N, 1); % Random x-coordinates
y = L * rand(N, 1); % Random y-coordinates

% Plot the initial random points
figure;
scatter(x, y, 20, 'r', 'filled'); 
axis equal;
xlim([0, L]); ylim([0, L]);
title('Initial Point Pattern - Unoptimized');
xlabel('x');
ylabel('y');
set(gca, 'Color', 'k');

% Initialize the Binary point grid for FFT to calculat S(K)
points = zeros(L, L);

% Intializ the gradient matrix to store the updated gradients from the optimization loop
grad_x = zeros(N, 1);
grad_y = zeros(N, 1);

%%%% " OPTIMIZATION LOOP TO ENSURE HYPERUNIF0RMITY " %%%%
for iter = 1:num_iterations

    %-------------Setup for the optimization Loop--------------%
    
    points(:) = 0; % Resets the grid back to 0 to update it 
    % Update the X and Y indices at every interation with updated points
    % Or the intial random intialization
    x_indices = max(1, min(L, round(x))); % Boundary conditions
    y_indices = max(1, min(L, round(y)));
    for i = 1:N
        points(y_indices(i), x_indices(i)) = 1;
    end
    
    % Compute Fourier transform of the pattern
    fft_pattern = fftshift(fft2(points));
    S_k = abs(fft_pattern).^2 / N^2; % Structure factor as the power spectrum of point intensity from Fourier daomian
    
    % Set up Fourier space for k, The wavenumber or k-space is intiated as follows: 
    [kx, ky] = meshgrid((-L/2:L/2-1) * (2 * pi / L), (-L/2:L/2-1) * (2 * pi / L));
    k = sqrt(kx.^2 + ky.^2); 
    
    % Mask for low-k values (target range)
    k_target_mask = (k > 0) & (k < target_k);

    %-------------additional plots for the setup loop--------------%

    if mod(iter, 1000) == 0 % Visualize every n iterations for efficiency        
        % Plot Fourier Grid for wavenumber k
        figure;
        imagesc(k);
        colormap('jet');
        axis equal;
        title(['Wavenumber Grid - Iteration ', num2str(iter)]);
        xlabel('kx'); ylabel('ky');
        colorbar;
        
        % Highlights the low k region or the targeted region
        figure;
        imagesc(k_target_mask);
        colormap('cool');
        axis equal;
        title(['Low-k Mask - Iteration ', num2str(iter)]);
        xlabel('kx'); ylabel('ky');
        colorbar;
    end
   
    if mod(iter, 500) == 0 % Plots to be geneared at diffrent intrvals of iteration   
        % Plot FFT Pattern 
        figure;
        imagesc(log(1 + abs(fft_pattern))); % Log scale for better dynamic range
        colormap('hot');
        axis equal;
        title(['FFT Pattern - Iteration ', num2str(iter)]);
        xlabel('kx'); ylabel('ky');
        colorbar;

        % Plot Binary Points Matrix Through which the Fourier Domain is   
        figure;
        imagesc(points);
        colormap('gray');
        axis equal;
        title(['Binary Points Matrix - Iteration ', num2str(iter)]);
        xlabel('Grid X'); ylabel('Grid Y');
        colorbar;
     end

    %------------------------------Gradient Adjustments-------------------------------%    
    % Adjust gradients based on low-k contributions

    grad_x(:) = 0; % Resets the matrix for x and y gradient to be updated again.
    grad_y(:) = 0; 
    

   % Calculates Pair-wise forces to avoid clustering for a uniform density :
    
   for i = 1:N
        for j = 1:N
            if i ~= j
                dx = x(i) - x(j); % Calculates the horizontal and vertical component of the distance
                dy = y(i) - y(j);

                % To account for the wrapping effect and respect peiodic boundaries:
                if dx > L / 2, dx = dx - L; end   % If dist. is too large subtract L to wrap it back in the domain
                if dx < -L / 2, dx = dx + L; end  % Similar but in opposite direction and adds L
                if dy > L / 2, dy = dy - L; end
                if dy < -L / 2, dy = dy + L; end
                
                dist_sq = dx^2 + dy^2 + 1e-6; % Adding e to avoid division by zero if 'r' gets too small
                force = 1 / dist_sq; % Inverse-square force (repulsive force), F = 1/r^2, here the sqaure is omitted
				     % Since the square root wasnt accounted for in the preceding line.
                
                % Accumulates gradients for both points for Pairwise repulsion force
                grad_x(i) = grad_x(i) + force * dx;
                grad_y(i) = grad_y(i) + force * dy; % The force is multiplied with the distance in x and y directions
            end
        end
    end
    
 % Low K suppression :

    % Identifies the points in the k-sapce grid that lies within the target mask to be suppressed	
    % Note that the k target mask is function of k, thus these indice are extracted from the wavenumber grid
    low_k_indices = find(k_target_mask);

    for idx = 1:length(low_k_indices) 
        
	% Map low-k contributions to spatial gradients (low k to amplitude in fft pattern grid)
        [ky_idx, kx_idx] = ind2sub(size(k), low_k_indices(idx));
        low_k_amplitude = S_k(ky_idx, kx_idx);
        
	% Gradient Descent:
        % Adjusting gradient for low k amplitude from the fft pattern grid with sinusodial Modulation Method 
        grad_x = grad_x - learning_rate * low_k_amplitude * sin(kx_idx * x);
        grad_y = grad_y - learning_rate * low_k_amplitude * sin(ky_idx * y);

    end
    
    % Update point positions using gradients
    x = x + learning_rate * grad_x;
    y = y + learning_rate * grad_y;
    
    % Apply periodic boundaries
    x = mod(x, L);
    y = mod(y, L);
    
    % Periodic status update for debugging
    if mod(iter, 1) == 0
        disp(['Iteration: ', num2str(iter)]);
    end
end
    %---------------------------------------------------------------------------% 

%-----------Plot the optimized pattern-----------%
figure;
scatter(x, y, 20, 'r', 'filled');
axis equal;
xlim([0, L]); ylim([0, L]);
title('Optimized Hyperuniform Pattern');
xlabel('x');
ylabel('y');
set(gca, 'Color', 'k'); % Black background for contrast

% Post-Optimization: Pair Correlation Function (g2(r))
max_r = 100; % Maximum distance for pair correlation function
num_bins_g2 = 100;
r_bin_edges = linspace(0, max_r, num_bins_g2 + 1);
r_bin_centers = (r_bin_edges(1:end-1) + r_bin_edges(2:end)) / 2;
g2_r = zeros(1, num_bins_g2);
density = N / (L * L);

% Calculate g2(r)
for i = 1:N
    for j = i+1:N
        dx = abs(x(i) - x(j));
        dy = abs(y(i) - y(j));
        if dx > L / 2, dx = L - dx; end
        if dy > L / 2, dy = L - dy; end
        
        r = sqrt(dx^2 + dy^2);
        bin_index = find(r_bin_edges <= r, 1, 'last');
        if bin_index <= num_bins_g2
            g2_r(bin_index) = g2_r(bin_index) + 2;
        end
    end
end
area_factor = pi * (r_bin_edges(2:end).^2 - r_bin_edges(1:end-1).^2);
g2_r = g2_r ./ (N * density * area_factor);

% Plot g2(r)
figure;
plot(r_bin_centers, g2_r, 'LineWidth', 2);
xlabel('r');
ylabel('g_2(r)');
title('Pair Correlation Function g_2(r)');
xlim([0, max_r]);
grid on;

% Post-Optimization: Structure Factor S(k)
S_k_radial = zeros(1, 50);
k_bin_edges = linspace(0, max(k(:)), 51);
k_bin_centers = (k_bin_edges(1:end-1) + k_bin_edges(2:end)) / 2;

for i = 1:50
    mask = (k >= k_bin_edges(i)) & (k < k_bin_edges(i + 1));
    if any(mask, 'all')
        S_k_radial(i) = mean(S_k(mask));
    else
        S_k_radial(i) = NaN;
    end
end

% Plot S(k) vs k
figure;
plot(k_bin_centers, S_k_radial, 'LineWidth', 2);
xlabel('k');
ylabel('S(k)');
title('Structure Factor S(k) vs Wavenumber k');
grid on;
