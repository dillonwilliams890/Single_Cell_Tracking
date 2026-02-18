function totalError=costfun(p, time, exper, kp, koff, MCV, MCHC, p50_sat) 

L = (0.75*MCV/pi)^(1/3);                  % length [L] 
x = linspace(0,L,30);       % set x domain
t=time';    %set time domain

options=odeset('RelTol',1e-4,'AbsTol',1e-4,'NormControl','off','InitialStep',1e-6,'NonNegative',1);  
pdefunc = @(r,t,u,dudx,p) pdefun(r,t,u,dudx,p, kp, koff, MCV, MCHC, p50_sat); % anonymous function
icfunc = @(r,p) pdeic(r,p, MCHC); % anonymous function
u = pdepe(2,pdefunc,icfunc,@pdebc,x,t,options,p); 
u1 = u(:,:,1);
u2 = u(:,:,2);
u3 = u(:,:,3);
u4 = u(:,:,4);
u5 = u(:,:,5);
 
sat=(mean((u3),2)./((mean((u3),2)+mean((u2),2))+mean((u4),2)))-exper; 


if any(mean((u4),2) < -0.01)
    sat=sat*1e6;% Hacky way to avoid negative values of polymer due to issue with published model
%     fprintf('neg')
end
totalError = sum((sat).^2, 'all');
end