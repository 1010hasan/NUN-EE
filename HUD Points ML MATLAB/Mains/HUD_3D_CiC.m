%%% CCM optimization using Cloud in cell deposition, later exported on line 116 (hypruniform_points.csv)

close all;

%%%%%%-------------- Parameters --------------------%%%%%%
N = 500;                 % Number of particles
L = 40;                  % Size of the cubic domain 
num_iterations = 15;     % Number of optimization iterations
learning_rate = 0.05;     % Smaller learning rate to avoid overshooting still not adaptable
target_k = 0.1;           % Target wavevector for low-k suppression
softening_length = 0.1 * L / (N^(1/3)); % Pairwise softening parameter
tempAmplitude = 0.002;    % Amplitude of random thermal kicks each iteration

%%%%%% Initialize 3D Particles %%%%%
x_initial = L * rand(N, 1);     
y_initial = L * rand(N, 1);
z_initial = L * rand(N, 1);
x = x_initial; 
y = y_initial; 
z = z_initial;

%%%%%% Precompute 3D k-Space Grid %%%%%
% Make sure the FFT grid is size LxLxL in y,x,z order to match how we fill it
[kx_grid, ky_grid, kz_grid] = meshgrid( ...
(-L/2 : L/2-1) * (2*pi/L), ...
(-L/2 : L/2-1) * (2*pi/L), ...
(-L/2 : L/2-1) * (2*pi/L) );
k_magnitude = sqrt(kx_grid.^2 + ky_grid.^2 + kz_grid.^2);

%%%%%% Plot Initial 3D Pattern (Continuous Positions) %%%%%
figure; 
scatter3(x_initial, y_initial, z_initial, 10, 'filled');
axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
title('Unoptimized Initial Pattern');
xlabel('X'); ylabel('Y'); zlabel('Z');
set(gca, 'Color', 'k');

%%%%%% Compute Initial S(k) Using CIC Deposition %%%%
grid_initial = zeros(L, L, L);
grid_initial = deposit_cic_3d(grid_initial, x_initial, y_initial, z_initial, L);
fft_initial = fftshift(fftn(grid_initial));
S_k_initial = abs(fft_initial).^2 / N^2;

%%%%%%----------------------- 3D Optimization Loop -----------------------%%%%%%
for iter = 1:num_iterations
    %  Deposit current positions onto a 3D grid fractionally (CIC)
    rho_field = zeros(L, L, L);
    rho_field = deposit_cic_3d(rho_field, x, y, z, L);
    
    % Compute 3D Structure Factor S(k)
    fft_pattern = fftshift(fftn(rho_field));
    S_k = abs(fft_pattern).^2 / N^2;
    
    % Calculate 3D Pairwise Repulsive Forces
    grad_x = zeros(N, 1); 
    grad_y = zeros(N, 1); 
    grad_z = zeros(N, 1);
    for i = 1:N
    for j = i+1:N
        dx = x(i) - x(j);
        dy = y(i) - y(j);
        dz = z(i) - z(j);
        % Apply periodic boundary corrections to find shortest displacement
        dx = dx - L * round(dx/L);
        dy = dy - L * round(dy/L);
        dz = dz - L * round(dz/L);
        dist_sq = dx^2 + dy^2 + dz^2 + softening_length^2;
        force = 1 / dist_sq;
        % Symmetric updates
        grad_x(i) = grad_x(i) + force * dx;
        grad_y(i) = grad_y(i) + force * dy;
        grad_z(i) = grad_z(i) + force * dz;
        grad_x(j) = grad_x(j) - force * dx;
        grad_y(j) = grad_y(j) - force * dy;
        grad_z(j) = grad_z(j) - force * dz;
    end
    end
    
    % Low-k Suppression
    low_k_mask = (k_magnitude > 0) & (k_magnitude < target_k);
    [idxY, idxX, idxZ] = ind2sub(size(low_k_mask), find(low_k_mask));
    for p = 1:length(idxX)
    kx_val = kx_grid(idxY(p), idxX(p), idxZ(p));
    ky_val = ky_grid(idxY(p), idxX(p), idxZ(p));
    kz_val = kz_grid(idxY(p), idxX(p), idxZ(p));
    S_k_val = S_k(idxY(p), idxX(p), idxZ(p));
    
    % Simple sinusoidal correction
    grad_x = grad_x - learning_rate * S_k_val * sin(kx_val * x);
    grad_y = grad_y - learning_rate * S_k_val * sin(ky_val * y);
    grad_z = grad_z - learning_rate * S_k_val * sin(kz_val * z);
    end
    
    %  Add a small random "thermal" kick to help avoid crystallization
    grad_x = grad_x + tempAmplitude*(rand(N,1) - 0.5);
    grad_y = grad_y + tempAmplitude*(rand(N,1) - 0.5);
    grad_z = grad_z + tempAmplitude*(rand(N,1) - 0.5);
    
    % Update positions with periodic boundaries
    x = mod(x + learning_rate * grad_x, L);
    y = mod(y + learning_rate * grad_y, L);
    z = mod(z + learning_rate * grad_z, L);
    
    % Monitor S(k<target_k) or visualize intermediate frames
    % if mod(iter, 50) == 0
    avgLowK = mean(S_k(low_k_mask));
    fprintf('Iteration %d: Mean S(k < %.3f) = %.5f\n', iter, target_k, avgLowK);
    % end
    figure(100);
    scatter3(x, y, z, 50, 'filled');
    axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
    title(['Iteration ', num2str(iter)]);
    drawnow;
end

%%%%%%----------- Export Optimized Points to CSV ------------%%%%%%
optimized_coords = [x, y, z];
writematrix(optimized_coords, 'hyperuniform_points.csv');

%%%%%%----------- Final 3D Visualization --------------%%%%%%
figure;
scatter3(x, y, z, 20, 'filled');
axis equal; xlim([0 L]); ylim([0 L]); zlim([0 L]);
title('Optimized 3D Hyperuniform Pattern (CIC Deposition)');
xlabel('X'); ylabel('Y'); zlabel('Z');

%%%%%%----------- Final Structure Factor vs. k -------------%%%%%%
[k_bins_init, S_init_rad] = compute_radial_Sk_3D(k_magnitude, S_k_initial);
[k_bins_final, S_final_rad] = compute_radial_Sk_3D(k_magnitude, S_k);

% Remove invalid points (NaN, Inf, 0) in S(k)
valid_init = ~isnan(S_init_rad) & ~isinf(S_init_rad) & (S_init_rad > 0) & (k_bins_init > 0);
valid_final = ~isnan(S_final_rad) & ~isinf(S_final_rad) & (S_final_rad > 0) & (k_bins_final > 0);

k_bins_init_valid = k_bins_init(valid_init);
k_bins_final_valid = k_bins_final(valid_final);
S_init_rad_valid = S_init_rad(valid_init);
S_final_rad_valid = S_final_rad(valid_final);

figure;
loglog(k_bins_init_valid, S_init_rad_valid, 'b-', 'LineWidth', 1.5); hold on;
loglog(k_bins_final_valid, S_final_rad_valid, 'r-', 'LineWidth', 1.5);
% Reference line S(k)=1
plot([min(k_bins_init_valid), max(k_bins_init_valid)], [1,1],'k--','LineWidth',1);
xlabel('Wavevector k');
ylabel('S(k)');
title('3D Structure Factor Comparison');
legend('Initial','Optimized','S(k)=1');
grid on; set(gca,'XScale','log','YScale','log');


%% ------------------------------------------------------------------------
%  Cloud-In-Cell (CIC) 3D Deposition
%  grid_in is size (Ly=dim1, Lx=dim2, Lz=dim3) for  (y,x,z) ordering
%  x,y,z are in [0, L].
function grid_out = deposit_cic_3d(grid_in, x, y, z, L)
    % grid_in is initially zeros(L,L,L). We'll accumulate fractional weights.
    grid_out = grid_in; 
    N = length(x);

    for i = 1:N
        % Wrap position into [0, L)
        xx = mod(x(i), L);
        yy = mod(y(i), L);
        zz = mod(z(i), L);

        % Integer base coordinates
        ix = floor(xx);
        iy = floor(yy);
        iz = floor(zz);

        % Fraction in each dimension
        fx = xx - ix;
        fy = yy - iy;
        fz = zz - iz;

        % Deposit onto the 8 surrounding corners, wrapping periodic boundaries
        for dx = 0:1
            for dy = 0:1
                for dz = 0:1
                    w = ((dx==0)*(1-fx) + (dx==1)*fx) * ...
                        ((dy==0)*(1-fy) + (dy==1)*fy) * ...
                        ((dz==0)*(1-fz) + (dz==1)*fz);

                    % 1-based indices with periodic wrap
                    gx = mod(ix+dx, L) + 1;
                    gy = mod(iy+dy, L) + 1;
                    gz = mod(iz+dz, L) + 1;

                    grid_out(gy, gx, gz) = grid_out(gy, gx, gz) + w;
                end
            end
        end
    end
end

%  Compute Radial S(k) in 3D by binning S(k) over |k|
function [k_bins, S_k_radial] = compute_radial_Sk_3D(k_magnitude, S_k)
    num_bins = 50;
    k_min = 0.05;  % Avoid bins too close to k=0
    k_max = max(k_magnitude(:));

    % Log-spaced bins
    k_edges = logspace(log10(k_min), log10(k_max), num_bins+1);
    k_bins = sqrt(k_edges(1:end-1).*k_edges(2:end));

    k_flat = k_magnitude(:);
    S_flat = S_k(:);

    S_k_radial = zeros(1,num_bins);
    counts     = zeros(1,num_bins);

    for i = 1:length(k_flat)
        val = k_flat(i);
        idx = find(val >= k_edges(1:end-1) & val < k_edges(2:end), 1);
        if ~isempty(idx)
            S_k_radial(idx) = S_k_radial(idx) + S_flat(i);
            counts(idx) = counts(idx) + 1;
        end
    end

    for b = 1:num_bins
        if counts(b)>0
            S_k_radial(b) = S_k_radial(b)/counts(b);
        else
            S_k_radial(b) = NaN;
        end
    end
end
