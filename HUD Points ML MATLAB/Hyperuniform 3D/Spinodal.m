%% 3D Spinodal Decomposition (Cahn–Hilliard Simulation) with Structure Factor Analysis

%% Parameters
N = 64;                % Grid points per dimension
L = 100;               % Physical domain size - for a cube
dx = L / N;            % Spatial grid spacing
dt = 0.1;              % Time step - can be tweaked further for numerical stability
nsteps = 1500;         % Number of time steps
plot_interval = 100;  % interval between plots

M = 1;                 % Mobility
kappa = 1;             % Interfacial energy parameter

%% Create spatial grid to visualize
x_lin = linspace(0, L, N);

[y_grid, x_grid, z_grid] = ndgrid(x_lin, x_lin, x_lin);

%% Set up Fourier space 
% Wave numbers for a domain length L with periodic boundaries
kvec = (2*pi/L) * [0:(N/2-1) -N/2:-1];  
[KX, KY, KZ] = ndgrid(kvec, kvec, kvec);
k2 = KX.^2 + KY.^2 + KZ.^2;
k4 = k2.^2;
k_magnitude = sqrt(KX.^2 + KY.^2 + KZ.^2);

%% Initialize order parameter phi with small random fluctuations around 0
phi = 0.01 * randn(N, N, N);
phi_initial = phi;  % Save the initial state for structure factor analysis

%% Precompute denominator for the semi-implicit update
denom = 1 + dt*(kappa*k4 - k2);

%% Main simulation loop
figure('Name','Spinodal Decomposition','NumberTitle','off');
for step = 1:nsteps
    % Compute the nonlinear term in real space: phi^3
    nonlinear = phi.^3;
    
    % Transform phi and the nonlinear term to Fourier space
    phi_hat = fftn(phi);
    nonlinear_hat = fftn(nonlinear);
    
    % Semi-implicit update in Fourier space
    phi_hat_new = (phi_hat - dt * k2 .* nonlinear_hat) ./ denom;
    
    % Transform back to real space
    phi = real(ifftn(phi_hat_new));
    
    %  Enforce conservation of the mean
    phi = phi - mean(phi(:));
    
    % Visualization every plot_interval steps
    if mod(step, plot_interval) == 0 || step == 1
        clf;
        isoValue = 0;
        p = patch(isosurface(x_grid, y_grid, z_grid, phi, isoValue));
        isonormals(x_grid, y_grid, z_grid, phi, p);
        set(p, 'FaceColor', 'yellow', 'EdgeColor', 'none');
        daspect([1 1 1]);
        view(3); axis tight;
        camlight; lighting phong;
        title(sprintf('Spinodal Decomposition (Step %d)', step));
        xlabel('X'); ylabel('Y'); zlabel('Z');
        drawnow;
    end
end

%% Final Visualization of the Spinodal Pattern
figure('Name','Final Spinodal Pattern','NumberTitle','off');
p = patch(isosurface(x_grid, y_grid, z_grid, phi, 0));
isonormals(x_grid, y_grid, z_grid, phi, p);
set(p, 'FaceColor', 'cyan', 'EdgeColor', 'none');
daspect([1 1 1]);
view(3); axis tight;
camlight; lighting phong;
title('Final 3D Spinodal Pattern');
xlabel('X'); ylabel('Y'); zlabel('Z');

%% Compute the Structure Factor S(k)
% defined S(k) = |FFT(phi)|^2, for continous field
% Compute for the initial state
phi0_hat = fftshift(fftn(phi_initial));
S_k_initial = abs(phi0_hat).^2 / numel(phi_initial);

% Compute for the final state
phi_final_hat = fftshift(fftn(phi));
S_k_final = abs(phi_final_hat).^2 / numel(phi);

%% Radially average the 3D structure factor
[k_bin_centers, S_k_initial_radial] = compute_radial_Sk_3D(k_magnitude, S_k_initial);
[~, S_k_final_radial] = compute_radial_Sk_3D(k_magnitude, S_k_final);

%% Plot the Structure Factor Comparison
figure;
loglog(k_bin_centers, S_k_initial_radial, 'b-', 'LineWidth', 2); hold on;
loglog(k_bin_centers, S_k_final_radial, 'r-', 'LineWidth', 2);
% Plot a reference line at S(k)=1 (if desired)
loglog([min(k_bin_centers) max(k_bin_centers)], [1 1], '--k', 'LineWidth', 1.5);
xlabel('Wavevector k');
ylabel('S(k)');
title('Structure Factor Comparison (Log-Log Scale)');
legend('Initial Pattern', 'Final Pattern', 'Reference S(k)=1');
xlim([min(k_bin_centers) max(k_bin_centers)]);
grid on;

%% Radial Averaging Function for 3D Structure Factor
function [k_bin_centers, S_k_radial] = compute_radial_Sk_3D(k_magnitude, S_k)    
    num_bins = 100;
    k_min = 0.01;  % lower bound to avoid log(phi)
    k_max = max(k_magnitude(:));
    
    % Create logarithmically spaced bin edges
    k_bin_edges = logspace(log10(k_min), log10(k_max), num_bins+1);
    % Compute geometric mean for bin centers.
    k_bin_centers = sqrt(k_bin_edges(1:end-1).*k_bin_edges(2:end));
    
    % Prepare arrays
    S_k_radial = zeros(1, num_bins);
    counts = zeros(1, num_bins);
    
    % Flatten the arrays
    k_flat = k_magnitude(:);
    S_flat = S_k(:);
    
    % Bin the data
    for i = 1:length(k_flat)
        k_val = k_flat(i);
        % Find the bin index for k_val
        bin_idx = find(k_val >= k_bin_edges(1:end-1) & k_val < k_bin_edges(2:end), 1);
        if ~isempty(bin_idx)
            S_k_radial(bin_idx) = S_k_radial(bin_idx) + S_flat(i);
            counts(bin_idx) = counts(bin_idx) + 1;
        end
    end
    
    % Average S(k) in each bin
    for i = 1:num_bins
        if counts(i) > 0
            S_k_radial(i) = S_k_radial(i) / counts(i);
        else
            S_k_radial(i) = NaN;
        end
    end
end
