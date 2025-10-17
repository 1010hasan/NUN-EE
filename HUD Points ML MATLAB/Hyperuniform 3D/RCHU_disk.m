% HYPERUNIFORM 3D GENERATOR - CIRCULAR DOMAIN
close all; clear; clc;

%% PARAMETERS
N = 5000;                   % Number of particles
R = 8.5;                    % Disk radius (mm)
H = 9;                      % Height (mm)
boundary_thickness = 1.5;   % Boundary wall thickness (mm)
num_iterations = 25;        % Optimization steps
thermal_kick = 0.001;       % Random displacement amplitude
learning_rate = 0.04;       % Gradient descent rate
target_k = 0.1;             % Wavevector suppression threshold

%% INITIALIZATION 
% Generate initial points in cylindrical domain
theta = 2*pi*rand(N,1);
r = R * sqrt(rand(N,1));    % Uniform radial distribution
z = H * rand(N,1);
[x,y] = pol2cart(theta,r);
points = [x, y, z];

% Create k-space grid
L = 2*R;  % Encompassing cube edge length
[KX, KY, KZ] = meshgrid(linspace(-pi, pi, L), ...
                 linspace(-pi, pi, L), ...
                 linspace(-pi, pi, H));
k_mag = sqrt(KX.^2 + KY.^2 + KZ.^2);

%% OPTIMIZATION LOOP 
for iter = 1:num_iterations
    % Calculate radial positions
    radii = sqrt(points(:,1).^2 + points(:,2).^2);
    
    % Core hyperuniform forces
    [gradX, gradY, gradZ] = deal(zeros(N,1));
    
    % Pairwise repulsive forces
    for i = 1:N-1
        for j = i+1:N
            dx = points(i,1) - points(j,1);
            dy = points(i,2) - points(j,2);
            dz = points(i,3) - points(j,3);
            
            % Periodic Z-boundary
            dz = dz - H*round(dz/H);
            
            dist = sqrt(dx^2 + dy^2 + dz^2 + 0.1^2);
            force = 1/dist^2;
            
            gradX(i) = gradX(i) + force*dx;
            gradX(j) = gradX(j) - force*dx;
            gradY(i) = gradY(i) + force*dy;
            gradY(j) = gradY(j) - force*dy;
            gradZ(i) = gradZ(i) + force*dz;
            gradZ(j) = gradZ(j) - force*dz;
        end
    end
    
    %  Radial confinement
    exceed_mask = radii > R;
    points(exceed_mask,1:2) = points(exceed_mask,1:2).*(R./radii(exceed_mask));
    
    % Boundary layer attraction
    boundary_mask = radii > (R - boundary_thickness);
    attraction = 0.05*(R - boundary_thickness - radii(boundary_mask));
    points(boundary_mask,1:2) = points(boundary_mask,1:2).*...
        (1 + attraction./radii(boundary_mask));
    
    %  Z-axis maintenance
    points(:,3) = mod(points(:,3) + learning_rate*gradZ + ...
                 thermal_kick*(rand(N,1)-0.5), H);
    
    %  Update positions
    points(:,1:2) = points(:,1:2) + learning_rate*[gradX, gradY];
    
    % Progress monitoring
    if mod(iter,5) == 0
        fprintf('Iteration %d: Boundary density = %.2f\n', ...
                iter, mean(boundary_mask));
        scatter3(points(:,1), points(:,2), points(:,3), 10, 'filled');
        axis equal; xlim([-R R]); ylim([-R R]); zlim([0 H]);
        title(sprintf('Iteration %d', iter)); drawnow;
    end
end

%% POST-PROCESSING 
% Final radial adjustment
radii = sqrt(points(:,1).^2 + points(:,2).^2);
points(radii > R,1:2) = points(radii > R,1:2).*(R./radii(radii > R));

% Export results
writematrix(points, 'hyperuniform_circle.csv');
save('domain_params.mat', 'R', 'H', 'boundary_thickness');

%% VISUALIZATION 
% Plot final configuration
subplot(1,2,1);
scatter(points(:,1), points(:,2), 10, points(:,3), 'filled');
axis equal; colorbar; title('XY Projection');
xlabel('X (mm)'); ylabel('Y (mm)');

subplot(1,2,2);
scatter(points(:,3), radii, 10, 'filled');
xlabel('Z (mm)'); ylabel('Radial Position (mm)');
title('Z-Radial Distribution');
ylim([0 R]);

%% FUNCTIONS 
function grid = deposit_cic_3d(points, L, H)
    % Cloud-In-Cell deposition for cylindrical domain
    grid = zeros(L, L, H);
    bin_size = L/2/R;
    
    for p = 1:size(points,1)
        x = points(p,1) + R;
        y = points(p,2) + R;
        z = points(p,3);
        
        ix = floor(x*bin_size) + 1;
        iy = floor(y*bin_size) + 1;
        iz = floor(z*bin_size) + 1;
        
        fx = x*bin_size - floor(x*bin_size);
        fy = y*bin_size - floor(y*bin_size);
        fz = z*bin_size - floor(z*bin_size);
        
        for dx = 0:1
            for dy = 0:1
                for dz = 0:1
                    weight = (1-abs(dx-fx)) * (1-abs(dy-fy)) * (1-abs(dz-fz));
                    grid(mod(ix+dx,L), mod(iy+dy,L), mod(iz+dz,H)) = ...
                        grid(mod(ix+dx,L), mod(iy+dy,L), mod(iz+dz,H)) + weight;
                end
            end
        end
    end
end