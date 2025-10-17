close all; clc;

%% ------------ Parameters -------------------- %%
N = 2000;           % number of particles
R = 30;            % cylinder radius in xy-plane
H = 10;            % cylinder height along z in [0,H]

% Monte Carlo
num_sweeps = 40;
steps_per_sweep = N;   % one attempted move per particle per sweep

% Temperature schedule
T_init = 1.0;
T_final= 0.01;
cool_exp = (T_final/T_init)^(1/(num_sweeps-1));

% Structure Factor
L = max(2*R,H);    % size for the LxLxL grid
k_target = 0.1;    % wavevector threshold for low-k sum

% Energy weighting
alpha = 1.0;       % weight for structure factor at k<k_target
beta  = 1.0;       % weight for pairwise repulsion sum(1/r^2)
eps_sq = 0.5^2;    % softening for 1/(r^2+eps^2)

% Random step size
max_step = 1.0;    % random displacement magnitude

%% ------------- steo 1- Initialize cylinder points --------- %%
[x, y, z] = init_points_cylinder(N, R, H);
% store initial as reference
x0 = x; y0 = y; z0 = z;

% 2) Compute initial S(k)
S_k_initial = measure_Sk(x, y, z, L, N);

%% -------------- step 2- Compute initial total energy ------------- %%
T = T_init;
E_current = total_energy(x, y, z, L, N, R, H, k_target, alpha, beta, eps_sq);
disp(['Initial E = ', num2str(E_current, '%.4f')]);

%% ----------- step 3- Monte Carlo Loop -------------- %%
figure('Name','MC Progress','Color','w');
for sweep = 1:num_sweeps
    for step_i = 1:steps_per_sweep
        % pick a random particle
        i = randi(N);
        oldx = x(i); oldy = y(i); oldz = z(i);
        
        % random displacement in (-max_step,+max_step)^3
        dx = max_step*(2*rand -1);
        dy = max_step*(2*rand -1);
        dz = max_step*(2*rand -1);
        
        % propose move
        x(i) = oldx + dx;
        y(i) = oldy + dy;
        z(i) = oldz + dz;
        
        % clamp in cylinder
        if z(i) < 0,  z(i)=0; end
        if z(i) > H,  z(i)=H; end
        rr = sqrt(x(i)^2 + y(i)^2);
        if rr > R
            x(i) = (R/rr)*x(i);
            y(i) = (R/rr)*y(i);
        end
        
        % new energy
        E_new = total_energy(x, y, z, L, N, R, H, k_target, alpha, beta, eps_sq);
        dE = E_new - E_current;
        
        % Metropolis accept/reject
        if dE>0
            if rand() > exp(-dE/T)
                % reject
                x(i)=oldx; y(i)=oldy; z(i)=oldz;
            else
                E_current=E_new; % accept
            end
        else
            E_current=E_new;  % accept
        end
    end
    
    % temperature cooling
    if sweep<num_sweeps
        T = T * cool_exp;
    end
    
    % quick plot
    clf;
    scatter3(x, y, z, 10, 'filled');
    axis equal;
    title(['Sweep ',num2str(sweep), ' / ', num2str(num_sweeps),...
           ', T=',num2str(T,'%.3f'), ', E=',num2str(E_current,'%.2f')]);
    drawnow;
end

%% -------------- step 4-  Final arrangement & S(k) -------------- %%
S_k_final = measure_Sk(x, y, z, L, N);

% Compare initial vs final S(k) on a loglog
figure('Name','Structure Factor Comparison','Color','w');
hold on;
k_bins = linspace(0.01, pi, length(S_k_final));  % approximate
loglog(k_bins, S_k_initial, 'b-','LineWidth',1.5);
loglog(k_bins, S_k_final,   'r-','LineWidth',1.5);
plot([k_bins(1),k_bins(end)],[1,1],'k--','LineWidth',1);
legend('Initial','Final','S(k)=1','Location','best');
title('Final S(k)');
xlabel('k'); ylabel('S(k)');
grid on;

%% -------------- step 5 - 3D Voronoi on final points  -------------- %%
points_final = [x, y, z];
[V, C] = voronoin(points_final);

figure('Name','3D Voronoi','Color','w');
hold on;
for iCell = 1:length(C)
    if all(C{iCell}~=1)  % skip infinite cells
        cverts = V(C{iCell}, :);
        try
            K = convhull(cverts);
            patch('Faces',K,'Vertices',cverts,'FaceColor',rand(1,3),...
                  'FaceAlpha',0.3,'EdgeColor','none');
        catch
        end
    end
end
scatter3(points_final(:,1), points_final(:,2), points_final(:,3), 10, 'k','filled');
axis equal;
title('3D Voronoi Diagram (Final points)');
view(3); hold off;

%% -------------- step 6- Export final points to CSV --------------%
out_filename = "cyl_monte_points.csv";
writematrix(points_final, out_filename);
fprintf('Exported final points to %s\n', out_filename);


%%%%%%%%%%----- Custom defined Functions-----------%%%%%%%%%%%%%%%%
% Randomly place N points in cylinder radius=R, height=H
function [x,y,z] = init_points_cylinder(N, R, H)
x=zeros(N,1); y=zeros(N,1); z=zeros(N,1);
count=0;
while count<N
    xx = (2*rand-1)*R;
    yy = (2*rand-1)*R;
    zz = rand*H;
    if xx^2 + yy^2 <= R^2
        count=count+1;
        x(count)=xx; y(count)=yy; z(count)=zz;
    end
end
end

% Full cost: E = alpha sum_{k<k_target} S(k) + beta sum_{i<j} [1/(r^2+eps_sq)]
function E = total_energy(x,y,z,L,N,R,H,k_target,alpha,beta,eps_sq)
E_rep = 0;
for i=1:N
    for j=i+1:N
        dx = x(i)-x(j);
        dy = y(i)-y(j);
        dz = z(i)-z(j);
        r2 = dx^2 + dy^2 + dz^2 + eps_sq;
        E_rep = E_rep + 1/r2;
    end
end

% sum_{k<k_target} S(k)
Sk_3d = occupancy_Sk(x,y,z,L,N);
[kx, ky, kz] = meshgrid(...
    (-L/2:L/2-1)*(2*pi/L),...
    (-L/2:L/2-1)*(2*pi/L),...
    (-L/2:L/2-1)*(2*pi/L));
kmag = sqrt(kx.^2 + ky.^2 + kz.^2);
mask = (kmag<k_target & kmag>0);
E_lowk = sum(Sk_3d(mask),'all');

E = alpha*E_lowk + beta*E_rep;
end

% Build occupancy grid, compute 3D FFT => S(k) = |F|^2 / N^2
function Sk_3d = occupancy_Sk(x,y,z,L,N)
% shift coords from cylinder center => [0,L]
xs = round(x + L/2);
ys = round(y + L/2);
zs = round(z);
xs(xs<1)=1;   xs(xs>L)=L;
ys(ys<1)=1;   ys(ys>L)=L;
zs(zs<1)=1;   zs(zs>L)=L;

occ = zeros(L,L,L); 
for i=1:N
    occ(ys(i), xs(i), zs(i))=1;
end
F = fftshift(fftn(occ));
Sk_3d = abs(F).^2 / (N^2);
end

% One-time measure of S(k) (flattened)
function S_k_rad = measure_Sk(x,y,z,L,N)
Sk_3d = occupancy_Sk(x,y,z,L,N);
S_k_rad = Sk_3d(:);
end
