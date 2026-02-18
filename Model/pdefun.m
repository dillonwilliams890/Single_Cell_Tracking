function [c,f,s] = pdefun(r,t,u,dudx,p, kp, koff, MCV, MCHC, p50_sat)

n=2.37; % this is differentfor each sample, should amke this a varible
[kd,kn,k2] = kparams(u,p); %get rate constants from param fitting function
kd=kd*10;   %adjust magnitude of rate constants so all intial guess can be unity
kn=kn*10^4;
k2=k2*10^4;
nc=11; n2=5;
DO2=1300; % diff constant of oxygen in um^2/s
DHb=15-(MCHC-20)/4; % diffusion constant of hb in um^2/s adjusted slightly per cell MCHC
Dp=1; %Polymer needed to have a diffusion constant to avoind breaking model
aO2=1.79*10^-6; %M/mmHg
PO2=9*7.6*aO2; %This hihg intermediate oxygen tension in the run, also potentially changes each experiment
p50=PO2/((1/(1/p50_sat-1))^(1/n)); % calc P50 for the cell with the saturation at high intermediate O2
%PDE system
c = [1; 1;1;1;1];
f = [DO2; DHb; DHb;Dp;0] .* dudx;
y = u(1);
F = (1/y)*(((y/aO2)/(p50/aO2))^n);
s = [kd.*(u(3)-F.*u(1).*u(2));
         kd.*(u(3)-F.*u(1).*u(2))-2.*((u(2).*kp-koff)).*u(5)-u(4).*n2.*k2.*u(2).^n2-nc.*kn.*(u(2).^(nc));
              -kd.*(u(3)-F.*u(1).*u(2));
                   (2.*((u(2).*kp-koff)).*u(5)+u(4).*n2.*k2.*u(2).^n2+nc.*kn.*(u(2).^(nc)));
                       abs(u(4).*k2.*u(2).^n2+kn.*(u(2).^(nc)))];
end
