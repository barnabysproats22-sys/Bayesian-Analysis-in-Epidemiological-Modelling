% Solutions for Assignment 3
%% 
%Import Data and shape into a structure.
x=importdata('RSVdata.csv');
t = ((x.data(:,1)-20)*7)+7;  %Put time in days
Y = x.data(:,2);

n=ones(1,length(x)); %Relic of Copied code.
%Population size
N=55e3;  %Scaled UK population
data=struct('n',n,'t',t,'Y',Y);

%theta found from experimentation.
theta_heuristic = [0.1 0.06 0.05 200];
%Define inital theta as posterior mode. Use -ve posterior to llow
%fminsearch
theta_initial = fminsearch(@(theta) -logLikelihoodSIR(theta,data,N)-logPrior(theta),theta_heuristic)

%Call the loglikelihood function for this value of theta given the data
logLikelihoodSIR(theta_initial,data,N);
%% 

set(0,'defaultaxesfontsize',17)
set(0,'defaultlinelinewidth',2)
%% 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% First inital run near data
n0 = 100;
iters = 2e4;
theta = theta_initial;
sigma = diag([0.02, 0.012, 0.001, 2]); % 2% of mean
myOutput=mcmcAdapt(iters,theta,sigma,n0,data);

beta_mu = mean(myOutput.theta([1000:1e4],1));
gamma_mu = mean(myOutput.theta([1000:1e4],2));
delta_mu = mean(myOutput.theta([1000:1e4],3));
iota_mu = mean(myOutput.theta([1000:1e4],4));

theta2 = [beta_mu, gamma_mu, delta_mu, iota_mu]

%% 
%Chain Params
iters = 1e4;
n0 = 100;

%Chain 1 Run from found means and variances.
%n0 = 100;
sigma = 2.38^2/4*myOutput.sigma;
%sigma = myOutput.sigma; %Put sigma back into adapt algorithm from where it left off.
%iters = 2e4;
theta = theta2;
myOutput1=mcmcAdapt(iters,theta,sigma,n0,data);

%% 

%Chain 2
%n0 = 100;
%iters = 2e4;
sigma = 2.38^2/4*myOutput.sigma;
theta = mvnrnd(theta2,5*sigma);  %Add noise to start from different place
myOutput2=mcmcAdapt(iters,theta,sigma,n0,data);

%% 

%Chain 3
%n0 = 100;
%iters = 2e4;
sigma = 2.38^2/4*myOutput.sigma;
theta = mvnrnd(theta2,5*sigma);  %Add noise to start from different place
myOutput3=mcmcAdapt(iters,theta,sigma,n0,data);

%% 

%Chain Analysis Each array gives mean and standard deviation for each
%parameter after removing a burn in.
mu_var1 = zeros(2,3);
for i = 1:4
mu_var1(1,i) = mean(myOutput1.theta([burn_in:iters],i));
mu_var1(2,i) = sqrt(var(myOutput1.theta([burn_in:iters],i)));
end

mu_var2 = zeros(2,3);
for i = 1:4
mu_var2(1,i) = mean(myOutput2.theta([burn_in:iters],i));
mu_var2(2,i) = sqrt(var(myOutput1.theta([burn_in:iters],i)));
end

mu_var3 = zeros(2,3);
for i = 1:4
mu_var3(1,i) = mean(myOutput3.theta([burn_in:iters],i));
mu_var3(2,i) = sqrt(var(myOutput1.theta([burn_in:iters],i)));
end


%% 
%Combine to one long chain to sample from. Burn in found from observing the
%trace plots
burn_in = 3000;
beta_final = [myOutput2.theta([burn_in:iters],1);myOutput3.theta([burn_in:iters],1)];
gamma_final = [myOutput2.theta([burn_in:iters],2);myOutput3.theta([burn_in:iters],2)];
delta_final = [myOutput2.theta([burn_in:iters],3);myOutput3.theta([burn_in:iters],3)];
iota_final = [myOutput2.theta([burn_in:iters],4);myOutput3.theta([burn_in:iters],4)];

%Estimated mean
theta_final = [mean(beta_final),mean(gamma_final),mean(delta_final),mean(iota_final)];

%Estimated standard deviations.
sigma_final = [sqrt(var(beta_final)),sqrt(var(gamma_final)),sqrt(var(delta_final)),sqrt(var(iota_final))];

%To plot
prevalence_final = [myOutput.prevalence;myOutput2.prevalence;myOutput3.prevalence];



%% 
%Plot Histograms of posteriors fo reach parameter.

figure (5)
clf
subplot(2,2,1)
histfit(beta_final)
xlabel('\beta')
ylabel('Probability')
title('Histograms of \beta Distribution')

subplot(2,2,2)
histfit(gamma_final)
xlabel('\gamma')
ylabel('Probability')
title('Histograms of \gamma Distribution')

subplot(2,2,3)
histfit(delta_final)
xlabel('\delta')
ylabel('Probability')
title('Histograms of \delta Distribution')

subplot(2,2,4)
histfit(iota_final)
xlabel('\iota')
ylabel('Probability')
title('Histograms of \iota Distribution')


%% 
%Trace Plots

figure(2)
clf
%Plot beta
subplot(2,2,1);
hold on
%plot(1:iters,myOutput.theta(:,1));
plot(1:iters,myOutput1.theta(:,1));
plot(1:iters,myOutput2.theta(:,1));
plot(1:iters,myOutput3.theta(:,1));
hold off
xlabel("Iteration");
ylabel('\beta');
title("Markov Chain Mixing for \beta")


%Plot gamma
subplot(2,2,2);
hold on
%plot(1:iters,myOutput.theta(:,2));
plot(1:iters,myOutput1.theta(:,2));
plot(1:iters,myOutput2.theta(:,2));
plot(1:iters,myOutput3.theta(:,2));
hold off
xlabel("Iteration");
ylabel('\gamma');
title("Markov Chain Mixing for \gamma")

%Plot I(0) itoa
subplot(2,2,3);
hold on
%plot(1:iters,myOutput.theta(:,4));
plot(1:iters,myOutput1.theta(:,4));
plot(1:iters,myOutput2.theta(:,4));
plot(1:iters,myOutput3.theta(:,4));
hold off
xlabel("Iteration");
ylabel("\iota");
title("Markov Chain Mixing for \iota")

%Plot delta
subplot(2,2,4);
hold on
%plot(1:iters,myOutput.theta(:,3));
plot(1:iters,myOutput1.theta(:,3));
plot(1:iters,myOutput2.theta(:,3));
plot(1:iters,myOutput3.theta(:,3));
hold off
xlabel("Iteration");
ylabel("\delta");
title("Markov Chain Mixing for \delta")

%% 

%Plot data against fitted model.

figure(3)
clf
%sig = [sqrt(myOutput.sigma(1,1)),sqrt(myOutput.sigma(2,2)),sqrt(myOutput.sigma(3,3)),sqrt(myOutput.sigma(4,4))];
sig = sigma_final;
theta = theta_final;
para = struct('beta',theta(1), 'gamma', theta(2), 'delta', theta(3), 'iota', theta(4),'N', N);
ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);
Classes1 = ODE_SIR_model(para,ICs,data.t(end));
%I1 = para.delta*Classes1.I;
I1 = quantile(prevalence_final,[0.5]);

theta = theta_final;
para = struct('beta',theta(1), 'gamma', theta(2), 'delta', theta(3), 'iota', theta(4),'N', N);
ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);
Classes2 = ODE_SIR_model(para,ICs,data.t(end));
%I2 = para.delta*Classes2.I;
I2 = quantile(prevalence_final,[0.025]);

theta = theta_final;
para = struct('beta',theta(1), 'gamma', theta(2), 'delta', theta(3), 'iota', theta(4),'N', N);
ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);
Classes3 = ODE_SIR_model(para,ICs,data.t(end));
%I3 = para.delta*Classes3.I;
I3 = quantile(prevalence_final,[0.975]);

theta = theta_heuristic;
para = struct('beta',theta(1), 'gamma', theta(2), 'delta', theta(3), 'iota', theta(4),'N', N);
ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);
ClassesT = ODE_SIR_model(para,ICs,data.t(end));
IT = para.delta*ClassesT.I;


hold on


T = transpose(0:max(Classes1.t));
T2 = 0:max(Classes1.t);
Imax = transpose(I2);
Imin = transpose(I3);
x = [T; fliplr(T)];
h0=fill([T2 fliplr(T2)], [I2 fliplr(I3)],'b','facealpha',0.2);
%fill(x,betwixt,'b','facealpha',0.3)
h1=plot(T,Imax,'b');
h2=plot(T,Imin,'b');
h3=plot(0:max(Classes1.t),I1,'r');
%hT=plot(0:max(Classes1.t),IT,'--k');
h4=scatter(data.t,data.Y,50,'k','filled');

hold off

xlabel('Time (Days)')
ylabel('Hospitalisation Incidence')
title('Posterior Fit with Confidence Intervals')

legend([h3 h0 h4], 'Mean Fit Model','Confidence Interval', 'Data')

%% 



%% 
%{
%Histograms from chain 1.
figure (1)
clf
subplot(2,2,1)
histfit(myOutput1.theta([100:1e3],1),10)
xlabel('\beta')
ylabel('Probability')
title('Histograms of \beta Distribution')

subplot(2,2,2)
histfit(myOutput1.theta([100:1e3],2),10)
xlabel('\gamma')
ylabel('Probability')
title('Histograms of \gamma Distribution')

subplot(2,2,3)
histfit(myOutput1.theta([100:1e3],3),10)
xlabel('\delta')
ylabel('Probability')
title('Histograms of \delta Distribution')

subplot(2,2,4)
histfit(myOutput1.theta([100:1e3],4),10)
xlabel('\iota')
ylabel('Probability')
title('Histograms of \iota Distribution')
%}


