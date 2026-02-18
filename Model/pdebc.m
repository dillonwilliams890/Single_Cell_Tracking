function [pl,ql,pr,qr] = pdebc(xl,ul,xr,ur,t,p)
C_fin=5*7.6; % intermediate low oxygen tension in mmHg, this also changes across experiments
aO2=1.79*10^-6;
oxy_fit=load('oxy_concentration_fit_2.mat');
cfit=oxy_fit.fittedmodel; %This is the oxygen gradient from the comsol model
if t<=3
    y=cfit(t)*aO2;
end
if t>3
    y=(C_fin*aO2);
end
pl = [0; 0; 0; 0; 0];
ql = [0; 0; 0; 0; 0];
pr = [ur(1)-y; 0; 0; 0; 0];
qr = [0; 1; 1; 1; 1];
end
