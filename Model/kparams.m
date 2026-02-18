function [kd, kn, k2] = kparams(u,p) 
kd = real(p(1));              % kd for Hb O2 dissociation
kn =real(p(2));             % rate constant for homogenous nucleuation
k2= real(p(3));               % rate constant for heterogenous nucleuation
end 
