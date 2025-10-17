function rectangular_hyperuniform_3D
    close all; clear;

    %%%%%% Domain & Parameters 
    Lx = 42;   % x-dimension (mm)
    Ly = 20;   % y-dimension (mm)
    Lz = 10;   % z-dimension (mm)

    N = 500;               % Number of particles
    num_iterations = 100;   % Number of optimization iterations
    learning_rate = 0.005;  % Rate for position updatesf
    target_k = 0.1;        % Wavevector cutoff for low-k suppression
    tempAmplitude = 0.002; % Thermal noise amplitude

    % Softening for pairwise repulsion
    avg_dim = (Lx + Ly + Lz)/3;
    softening_length = 0.1 * avg_dim / (N^(1/3));

    %%%%%% Initializing Particles  
    x = Lx * rand(N,1);
    y = Ly * rand(N,1);
    z = Lz * rand(N,1);

    %%%%%% Construct k-Space Grid for Rectangular Domain 
    % Defining Nx, Ny, Nz as integer grid sizes. For simplicity, let Nx=Lx
    % adjust for diff dimensions
    Nx = round(Lx); 
    Ny = round(Ly);
    Nz = round(Lz);

    % kx ranges from -pi/dx to +pi/dx in discrete steps
    [kx_grid, ky_grid, kz_grid] = meshgrid(...
        (-Nx/2 : Nx/2-1)*(2*pi/Lx), ...
        (-Ny/2 : Ny/2-1)*(2*pi/Ly), ...
        (-Nz/2 : Nz/2-1)*(2*pi/Lz) );
    k_magnitude = sqrt(kx_grid.^2 + ky_grid.^2 + kz_grid.^2);

    %%%%%% Plot Initial Distribution 
    figure; 
    scatter3(x, y, z, 15, 'filled');
    axis equal;
    xlim([0 Lx]); ylim([0 Ly]); zlim([0 Lz]);
    title('Unoptimized Initial Pattern');
    xlabel('X'); ylabel('Y'); zlabel('Z');
    set(gca, 'Color', 'k');

    %%%%%%- Compute Initial S(k) Using CIC in a Rectangular Grid %%%%%%
    rect_grid_init = zeros(Ny, Nx, Nz);  % (y,x,z) to match typical MATLAB ordering
    rect_grid_init = deposit_cic_rect_3d(rect_grid_init, x, y, z, Lx, Ly, Lz);
    fft_initial = fftshift(fftn(rect_grid_init));
    S_k_initial = abs(fft_initial).^2 / N^2;

    %%%%%%- Optimization Loop -%%%%%%
    for iter = 1:num_iterations

        % Deposit current positions in a rectangular 3D grid
        rect_grid = zeros(Ny, Nx, Nz);
        rect_grid = deposit_cic_rect_3d(rect_grid, x, y, z, Lx, Ly, Lz);

        % Compute 3D Structure Factor S(k)
        fft_pattern = fftshift(fftn(rect_grid));
        S_k = abs(fft_pattern).^2 / N^2;

        % Calculate 3D Pairwise Repulsive Forces
        grad_x = zeros(N,1);
        grad_y = zeros(N,1);
        grad_z = zeros(N,1);
        for i = 1:N
            for j = i+1:N
                dx = x(i) - x(j);
                dy = y(i) - y(j);
                dz = z(i) - z(j);
                % Apply rectangular periodic boundary corrections
                dx = dx - Lx * round(dx/Lx);
                dy = dy - Ly * round(dy/Ly);
                dz = dz - Lz * round(dz/Lz);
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

            grad_x = grad_x - learning_rate * S_k_val * sin(kx_val * x);
            grad_y = grad_y - learning_rate * S_k_val * sin(ky_val * y);
            grad_z = grad_z - learning_rate * S_k_val * sin(kz_val * z);
        end

        % Add a small random thermal kick
        grad_x = grad_x + tempAmplitude * (rand(N,1) - 0.5);
        grad_y = grad_y + tempAmplitude * (rand(N,1) - 0.5);
        grad_z = grad_z + tempAmplitude * (rand(N,1) - 0.5);

        % Update positions (rectangular periodic boundaries)
        x = mod(x + learning_rate * grad_x, Lx);
        y = mod(y + learning_rate * grad_y, Ly);
        z = mod(z + learning_rate * grad_z, Lz);

        % Display progress
        avgLowK = mean(S_k(low_k_mask));
        fprintf('Iteration %d: Mean S(k<%.3f) = %.5f\n', iter, target_k, avgLowK);

        figure(100);
        scatter3(x, y, z, 40, 'filled');
        axis equal; xlim([0 Lx]); ylim([0 Ly]); zlim([0 Lz]);
        title(['Iteration ', num2str(iter)]);
        drawnow;
    end

    %%%%%% Export Optimized Points to CSV %%%%%%
    optimized_coords = [x, y, z];
    writematrix(optimized_coords, 'hyperuniform_points_rect.csv');
    disp('Saved final (x,y,z) to hyperuniform_points_rect.csv');

    %%%%%% Final Visualization %%%%%%
    figure;
    scatter3(x, y, z, 30, 'filled');
    axis equal; xlim([0 Lx]); ylim([0 Ly]); zlim([0 Lz]);
    title('Optimized 3D Hyperuniform Pattern (Rectangular Domain)');
    xlabel('X'); ylabel('Y'); zlabel('Z');

    %%%%%% Final Structure Factor vs. k %%%%%%
    [k_bins_init, S_init_rad] = compute_radial_Sk_3D(k_magnitude, S_k_initial);
    [k_bins_final, S_final_rad] = compute_radial_Sk_3D(k_magnitude, S_k);

    valid_init = ~isnan(S_init_rad) & ~isinf(S_init_rad) & (S_init_rad > 0) & (k_bins_init > 0);
    valid_final = ~isnan(S_final_rad) & ~isinf(S_final_rad) & (S_final_rad > 0) & (k_bins_final > 0);
    k_bins_init_valid = k_bins_init(valid_init);
    k_bins_final_valid = k_bins_final(valid_final);
    S_init_rad_valid = S_init_rad(valid_init);
    S_final_rad_valid = S_final_rad(valid_final);

    figure;
    loglog(k_bins_init_valid, S_init_rad_valid, 'b-', 'LineWidth', 1.5); hold on;
    loglog(k_bins_final_valid, S_final_rad_valid, 'r-', 'LineWidth', 1.5);
    plot([min(k_bins_init_valid), max(k_bins_init_valid)], [1,1], 'k--','LineWidth',1);
    xlabel('Wavevector k');
    ylabel('S(k)');
    title('Rectangular 3D Structure Factor Comparison');
    legend('Initial','Optimized','S(k)=1','Location','best');
    grid on; set(gca,'XScale','log','YScale','log');
end

%% --
%  deposit_cic_rect_3d: Cloud-In-Cell for a rectangular Ny x Nx x Nz grid
%  x,y,z in [0,Lx], [0,Ly], [0,Lz].
function grid_out = deposit_cic_rect_3d(grid_in, x, y, z, Lx, Ly, Lz)
    grid_out = grid_in; 
    [Ny, Nx, Nz] = size(grid_in);
    Np = length(x);

    for i = 1:Np
        xx = mod(x(i), Lx);
        yy = mod(y(i), Ly);
        zz = mod(z(i), Lz);

        % Map continuous coords -> discrete indices
        % E.g. xCell = floor(xx * Nx/Lx)
        ix = floor(xx * Nx/Lx);
        iy = floor(yy * Ny/Ly);
        iz = floor(zz * Nz/Lz);

        % Fraction in each dimension
        fx = (xx * Nx/Lx) - ix;
        fy = (yy * Ny/Ly) - iy;
        fz = (zz * Nz/Lz) - iz;

        for dx = 0:1
            for dy = 0:1
                for dz = 0:1
                    w = ((dx==0)*(1-fx) + (dx==1)*fx) * ...
                        ((dy==0)*(1-fy) + (dy==1)*fy) * ...
                        ((dz==0)*(1-fz) + (dz==1)*fz);

                    gx = mod(ix+dx, Nx);
                    gy = mod(iy+dy, Ny);
                    gz = mod(iz+dz, Nz);

                    grid_out(gy+1, gx+1, gz+1) = grid_out(gy+1, gx+1, gz+1) + w;
                end
            end
        end
    end
end

%% --
%  compute_radial_Sk_3D: bin S(k) by magnitude of k
function [k_bins, S_k_radial] = compute_radial_Sk_3D(k_magnitude, S_k)
    num_bins = 50;
    k_min = 0.05; 
    k_max = max(k_magnitude(:));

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
