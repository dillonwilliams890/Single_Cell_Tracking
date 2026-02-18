function [sat, massp]=kinetics(p, time, exper, kp, koff, MCV, MCHC, p50_sat) 

L = (0.75*MCV/pi)^(1/3);                  % length [L] 
x = linspace(0,L,30);       % set x domain
t=time';    %set time domain

options=odeset('RelTol',1e-4,'AbsTol',1e-4,'NormControl','off','InitialStep',1e-6,'NonNegative',1);  
pdefunc = @(r,t,u,dudx,p) pdefun(r,t,u,dudx,p, kp, koff, MCV, MCHC, p50_sat); % anonymous function
icfunc = @(r,p) pdeic(r,p, MCHC); % anonymous function
u = pdepe(2,pdefunc,icfunc,@pdebc,x,t,options,p); 
% global exper 
u1 = u(:,:,1);
u2 = u(:,:,2);
u3 = u(:,:,3);
u4 = u(:,:,4);
u5 = u(:,:,5);
 
sat=(mean((u3),2)./((mean((u3),2)+mean((u2),2))+mean((u4),2)))-exper; 
massp=mean(mean(u4(end,:)))/u3(1,1);
% 
% options=odeset('RelTol',1e-7,'AbsTol',1e-7); 
% pdefunc = @(r,t,u,dudx,p) pdefun(r,t,u,dudx,p, kp, koff, MCV, MCHC, p50_sat); % anonymous function
% icfunc = @(r,p) pdeic(r,p, MCHC); % anonymous function
% u = pdepe(2,pdefunc,icfunc,@pdebc,x,t,options,p); 
% % global exper 
% u1 = u(:,:,1);
% u2 = u(:,:,2);
% u3 = u(:,:,3);
% u4 = u(:,:,4);
% u5 = u(:,:,5);
% satu=(mean((u3),2)./((mean((u3),2)+mean((u2),2))+mean((u4),2))); 
% sat=(mean((u3),2)./((mean((u3),2)+mean((u2),2))+mean((u4),2)))-exper; 
% massp=mean(mean(u4(end,:)))/u3(1,1);
% mass=(mean((u4),2))/u3(1,1);
% sat=abs(saturation);
% txt = {['d = ' num2str(p)]};
% text(2,0.5,txt)

% plot(time,satu)
% sat=mean(real(u3),2)-exper'; 
end