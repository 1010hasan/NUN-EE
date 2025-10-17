close all; clear; clc;

%% USER PARAMETERS 
electrode.L = 40;       % Original X-dim [mm]
electrode.W = 17;       % Original Y-dim [mm]
electrode.H = 10;       % Original Z-dim [mm]
electrode.rod_radius = 0.36; % Target radius [mm]

% Domain expansion parameters
scaling_factor = 1.25;  % Expansion factor 
thermal_kick = 0.001;   % Random displacement amplitude

% Optimization controls
num_iterations = 25;    % Optimization steps
learning_rate = 0.035;  % Gradient descent rate
target_k = 0.1;         % Wavevector suppression threshold

%% DOMAIN SETUP 
% Calculate expanded domain with INTEGER dimensions
domain.L = round(electrode.L * scaling_factor);  % Force integer size
domain.W = round(electrode.W * scaling_factor);
domain.H = round(electrode.H * scaling_factor);

% Recalculating buffer with rounded dimensions
buffer.x = (domain.L - electrode.L)/2;
buffer.y = (domain.W - electrode.W)/2;
buffer.z = (domain.H - electrode.H)/2;

% Particle count with density scaling
original_density = 150/(electrode.L*electrode.W*electrode.H);
N = round(original_density * domain.L*domain.W*domain.H);

fprintf(['Domain Setup:\n'...
         '  Expanded: %d x %d x %d mm\n'...
         '  Buffer:   %.1f, %.1f, %.1f mm\n'...
         '  Particles:%d\n'],...
         domain.L, domain.W, domain.H,...
         buffer.x, buffer.y, buffer.z, N);

%% ====================== INITIALIZATION ======================
% Particle positions in expanded domain
rng(42); % Reproducing randomness
X = domain.L * rand(N,1);
Y = domain.W * rand(N,1);
Z = domain.H * rand(N,1);

% Wavevector space grid 
[kx, ky, kz] = meshgrid(...
    (-floor(domain.L/2):ceil(domain.L/2)-1)*(2*pi/domain.L),...
    (-floor(domain.W/2):ceil(domain.W/2)-1)*(2*pi/domain.W),...
    (-floor(domain.H/2):ceil(domain.H/2)-1)*(2*pi/domain.H));
k_mag = sqrt(kx.^2 + ky.^2 + kz.^2);

% Adaptive softening length
soft_length = 0.07 * (domain.L*domain.W*domain.H/N)^(1/3);

%% OPTIMIZATION LOOP
S_k_history = zeros(num_iterations, 50);
force_scale = [domain.L, domain.W, domain.H]/max([domain.L, domain.W, domain.H]);

for iter = 1:num_iterations
    % Density field deposition 
    rho = zeros(domain.W, domain.L, domain.H); % Explicit integer dimensions
    rho = deposit_cic_3d(rho, X, Y, Z, domain);
    
    % Structure factor calculation
    S_k = abs(fftshift(fftn(rho))).^2 / N^2;
    [k_bins, S_radial] = compute_radial_Sk_3D(k_mag, S_k);
    S_k_history(iter,:) = S_radial;
    
    % Pairwise repulsive forces
    [gradX, gradY, gradZ] = deal(zeros(N,1));
    for i = 1:N
        for j = i+1:N
            % Periodic boundary corrections
            dx = X(i)-X(j) - domain.L*round((X(i)-X(j))/domain.L);
            dy = Y(i)-Y(j) - domain.W*round((Y(i)-Y(j))/domain.W);
            dz = Z(i)-Z(j) - domain.H*round((Z(i)-Z(j))/domain.H);
            
            dist_sq = dx^2 + dy^2 + dz^2 + soft_length^2;
            force = 1/dist_sq;
            
            % Anisotropic force scaling
            gradX(i) = gradX(i) + force*dx*force_scale(1);
            gradX(j) = gradX(j) - force*dx*force_scale(1);
            gradY(i) = gradY(i) + force*dy*force_scale(2);
            gradZ(i) = gradZ(i) + force*dz*force_scale(3);
            gradZ(j) = gradZ(j) - force*dz*force_scale(3);
        end
    end
    
    % Low-k suppression term
    low_k_mask = (k_mag > 0) & (k_mag < target_k);
    [y_idx, x_idx, z_idx] = ind2sub(size(low_k_mask), find(low_k_mask));
    
    for p = 1:length(x_idx)
        kx_val = kx(y_idx(p), x_idx(p), z_idx(p));
        ky_val = ky(y_idx(p), x_idx(p), z_idx(p));
        kz_val = kz(y_idx(p), x_idx(p), z_idx(p));
        
        gradX = gradX - learning_rate * S_k(y_idx(p),x_idx(p),z_idx(p)) * ...
                sin(kx_val * X) * force_scale(1);
        gradY = gradY - learning_rate * S_k(y_idx(p),x_idx(p),z_idx(p)) * ...
                sin(ky_val * Y) * force_scale(2);
        gradZ = gradZ - learning_rate * S_k(y_idx(p),x_idx(p),z_idx(p)) * ...
                sin(kz_val * Z) * force_scale(3);
    end
    
    % Position updates with thermal noise
    X = mod(X + learning_rate*(gradX + thermal_kick*(rand(N,1)-0.5)), domain.L);
    Y = mod(Y + learning_rate*(gradY + thermal_kick*(rand(N,1)-0.5)), domain.W);
    Z = mod(Z + learning_rate*(gradZ + thermal_kick*(rand(N,1)-0.5)), domain.H);
    
    % Progress monitoring
    if mod(iter,5) == 0
        fprintf('Iter %d: Avg NN = %.2f mm\n', iter, mean(pdist([X,Y,Z])));
        scatter3(X,Y,Z,20,'filled');
        axis equal; xlim([0 domain.L]); ylim([0 domain.W]); zlim([0 domain.H]); 
        title(sprintf('Iteration %d',iter)); drawnow;
    end
end

%% EXPORT RESULTS
writematrix([X,Y,Z], 'hyperuniform_points_expanded.csv');
save('cad_parameters.mat','domain','buffer','electrode');

% Final structure factor plot
figure;
loglog(k_bins, S_k_history(1,:), 'b:', k_bins, S_k_history(end,:), 'r-');
xlabel('Wavevector k (mm^{-1})'); ylabel('S(k)');
legend('Initial','Optimized'); grid on;
title('Structure Factor Evolution');

%% FUNCTIONS
function grid = deposit_cic_3d(grid, x, y, z, domain)
    % Cloud-in-Cell deposition with integer grid handling
    for n = 1:length(x)
        % Periodic boundary wrapping
        xx = mod(x(n), domain.L);
        yy = mod(y(n), domain.W);
        zz = mod(z(n), domain.H);
        
        % Base indices
        ix = floor(xx);
        iy = floor(yy);
        iz = floor(zz);
        
        % Fractional parts
        fx = xx - ix;
        fy = yy - iy;
        fz = zz - iz;
        
        % 8-cell contribution
        for dx = 0:1
            for dy = 0:1
                for dz = 0:1
                    weight = (1-abs(dx-fx)) * (1-abs(dy-fy)) * (1-abs(dz-fz));
                    
                    x_idx = mod(ix + dx, domain.L) + 1;
                    y_idx = mod(iy + dy, domain.W) + 1;
                    z_idx = mod(iz + dz, domain.H) + 1;
                    
                    grid(y_idx, x_idx, z_idx) = grid(y_idx, x_idx, z_idx) + weight;
                end
            end
        end
    end
end

function [k_bins, S_radial] = compute_radial_Sk_3D(k_mag, S_k)
    % Radial averaging
    num_bins = 50;
    k_edges = logspace(log10(0.1), log10(max(k_mag(:))), num_bins+1);
    k_bins = sqrt(k_edges(1:end-1).*k_edges(2:end));
    
    [S_radial, counts] = deal(zeros(1, num_bins));
    
    for idx = 1:numel(k_mag)
        k_val = k_mag(idx);
        if k_val == 0, continue; end % Skip k=0
        
        bin_idx = find(k_val >= k_edges(1:end-1) & k_val < k_edges(2:end), 1);
        if ~isempty(bin_idx)
            S_radial(bin_idx) = S_radial(bin_idx) + S_k(idx);
            counts(bin_idx) = counts(bin_idx) + 1;
        end
    end
    
    valid = counts > 0;
    S_radial(valid) = S_radial(valid) ./ counts(valid);
    S_radial(~valid) = NaN;
end