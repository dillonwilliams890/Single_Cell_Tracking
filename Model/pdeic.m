function u0 = pdeic(r,p, MCHC)
aO2=1.79*10^-6;
%calculate activity coefficient using Ferrone's simlplified model
nu=0.77;
c=MCHC*0.01;
phi=nu*c;
gamma=exp(8*phi/((1-phi)^2));
act=gamma*c;
conc=1000*act/64500; % convert to M
u0 = [160*aO2; 0; conc; 0; 0];
end