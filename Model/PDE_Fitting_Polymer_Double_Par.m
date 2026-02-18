clc; clear;
%Import all cell data and saturation curves
sat_data = readtable('path_to_sat_data.xlsx');
cell_data=readtable('path_to_cell_data.xlsx');
%Right now I'm adjusting the MCHC and MCV distributions to fit the QAC
%distributions
MCHCs=cell_data.MCHC;
pMCHCs = tiedrank(MCHCs) / (numel(MCHCs) + 1);
MCHCnorm = norminv(pMCHCs, 33.4, 3.2);
MCVs=cell_data.MCV;
pMCVs = tiedrank(MCVs) / (numel(MCVs) + 1);
MCVnorm = norminv(pMCVs, 90.1, 17.1);
t=(sat_data.Var1)./167; %Get time from frame sin sat data
T_combined=table();
sat_cell={};
j=1;
%Iterate through the cells and fit the system of PDEs
for i=2:2%1:height(cell_data)
    %Get cell info 
    cell_name=cell_data.name{i};
    MCHC=MCHCnorm(i);
    MCV=MCVnorm(i);
    p50_sat=cell_data.p50(i);
    n=2.37;
    %Calculate activity coefficient
    nu=0.77;
    c=MCHC*0.01;
    phi=nu*c;
    gamma=exp(8*phi/((1-phi)^2));
    act=gamma*c;
    conc=1000*act/64500;
    %Get cell saturation at high intermediate O2 to calculate p50
    aO2=1.79*10^-6; %M/mmHg
    PO2=9*7.6*aO2;
    p50=PO2/((1/(1/p50_sat-1))^(1/n));
    PO2_2=5*7.6*aO2;
    %Get cell saturation at low intermediate O2 for initial guess on koff
    %based on polymer mass
    sat_inf=cell_data.sat_fin(i);
    phi=(sat_inf)/((PO2_2/p50)^n);
    kp=5*10^6;
    koff=phi*kp*conc;
    %If the cell has no MCV, no saturation at high intermediate O2, or MCHC
    %outside of range pass
    if isnan(MCV)
        ps=[nan nan nan nan nan];
        tab = table({cell_name},ps);
        T_combined = [T_combined; tab];
        saturation_fit=[nan nan nan];
        sat_cell{j}={cell_name,saturation_fit};
        continue; % Skip the rest of the loop for this iteration
    end
    if isnan(p50_sat)
        ps=[nan nan nan nan nan];
        tab = table({cell_name},ps);
        T_combined = [T_combined; tab];
        saturation_fit=[nan nan nan];
        sat_cell{j}={cell_name,saturation_fit};
        continue; % Skip the rest of the loop for this iteration
    end
    if MCHC>50 || MCHC<20
        ps=[nan nan nan nan nan];
        tab = table({cell_name},ps);
        T_combined = [T_combined; tab];
        saturation_fit=[nan nan nan];
        sat_cell{j}={cell_name,saturation_fit};
        continue; % Skip the rest of the loop for this iteration
    end
    %Get the saturation raw data and clean nans
    saturations=sat_data{:,i+1};
    saturations_clean = saturations(~isnan(saturations));
    saturations_clean_norm=saturations_clean./mean(saturations_clean(1:30));
    t_clean=t(~isnan(saturations));
    exper=saturations_clean_norm;
    time=t_clean';
    %Initial guess and upper and lower bounds for the paramters
    p0=[1,1,1, 1]; %kd, kn, k2, koff
    lb=[1*10^-1,1*10^-1,1*10^-1, 0.5]; %lower bound 
    ub=[1*10^1,2*10^2,2*10^2, 1.5]; %upper bound 
    %Set options for fmincon
    options = optimoptions('fmincon','Algorithm','interior-point','Display','iter','FiniteDifferenceStepSize',1e-1);
    %Need to pass multiple varible of the cell data through the cost
    %function to use in PDE function so made anonymous function
    fun = @(p) costfun((p), time, exper, kp, koff, MCV, MCHC, p50_sat);
    try  %try to fit
        [p, minError] = fmincon(fun ,p0, [], [], [], [], lb, ub,[], options);
    catch
        warning('An error occurred. Proceeding with default value.');
        ps=[nan nan nan nan];
        tab = table({cell_name},ps);
        T_combined = [T_combined; tab];
        saturation_fit=[nan nan nan];
        sat_cell{j}={cell_name,saturation_fit};
        continue
        % Optionally, display information about the error
%         disp(['Error message: ' ME.message]); 
    end
    %With the optimized parameters run the pdf function to get the fit
    [sat, massp]=kinetics((p), time, exper, kp, koff, MCV, MCHC, p50_sat);
    %Store all the rate constants, fit data, and raw data with
    %corresponding cell
    ps = ([p(1)*10,p(2)*10^4, p(3)*10^4, p(4)*koff, massp]);
    tab = table({cell_name},ps);
    T_combined = [T_combined; tab]; 
    saturation_fit=[time' sat exper];
    sat_cell{j}={cell_name,saturation_fit};
    j=j+1;
end
%plot
num_plots = height(T_combined);
% % Create a figure window
figure;
for i = 1:num_plots
    subplot(1, 1, i);
    t=sat_cell{i}{2}(:,1);
    sat=sat_cell{i}{2}(:,3);
    fit=sat_cell{i}{2}(:,3)+sat_cell{i}{2}(:,2);
    % Add a title to the current subplot
    title(['Plot ' num2str(i)]);
    plot(t,sat,'ko')
    hold on 
    plot(t,fit,'r-','LineWidth', 2)
    % Optional: Add labels and adjust axis limits
    xlabel('Time (s)')
    ylabel('Saturation')
    ylim([0, 1]);
    xlim([0,5]);
end
