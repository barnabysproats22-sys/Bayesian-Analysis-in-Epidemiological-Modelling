% Q1e - function to perform adaptive MCMC for all of the parameters
function [output] = mcmcAdapt(iters,startingValue,sigma0,n0,data)
% define acceptance rate monitors
accept=0;
reject=0;
% current value for the MCMC is theta
theta=startingValue;
N=55e3;
% initial proposal covariance matrix is sigma0
% current estimates of posterior covariance matrix and mean are sigma and
% mu
sigma=sigma0;
mu=0;
epsilon=10^-6; % a small value -- zero will probably be ok.
% prepare storage of output
stored=zeros(iters,length(theta));
prevalence=zeros(iters,1+max(data.t));
for i=1:iters
    % Generate a new proposal for beta - use optimal scaling result
    proposal=mvnrnd(theta,2.38^2/3*sigma);
    % check proposal is in range
    if min(proposal)>0 && proposal(4)<N
        % calculate log acceptance ratio (may be bigger than 1)
        lar = logLikelihoodSIR(proposal,data,N) - logLikelihoodSIR(theta,data,N);
        % don't forget the prior ratio!
        %lar = lar + logPrior(proposal) - logPrior(theta);
        % generate a random number between 0 and 1;
        u = unifrnd(0,1);
        % accept if lar>log(u) iff ap>u 
        if lar>log(u)
            % the proposal becomes the new value of theta
            theta=proposal;
            accept=accept+1;
        else
            reject=reject+1;
        end
    else
        % automatically reject outside the range for theta (as it has prior
        % density zero).
        reject=reject+1;
    end
    % store parameters for output every iteration (at the moment)
    stored(i,:)=theta;
    % recalculate and store trajectory for output
    % (ok so I know I could do better/faster coding here, but I wanted to
    % keep the MH part of the MCMC as simple as possible).
    para = struct('beta',theta(1),'gamma',theta(2),'delta',theta(3),'iota',theta(4),'N',N); 
    ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);
    Classes=ODE_SIR_model(para,ICs,max(data.t));
    prevalence(i,:) = para.delta*Classes.I;  %To work with how problem set up.
    % Update our estimate of sigma using the AM algorithm
    if i==n0
        mu=mean(stored(1:i,:),1); % mean over first component
        sigma=cov(stored(1:i,:))+epsilon*eye(4);
    elseif i>n0
        muPrevious=mu;
        mu=(i*mu+stored(i,:))/(i+1);
        sigma=(i-1)/i*sigma+(stored(i,:)'*stored(i,:)+i*muPrevious'*muPrevious-(i+1)*mu'*mu+epsilon*eye(4))/i;
        % Matlab is sensitive to even tiny amounts of non-symmetry from numerical errors - this trick enforces symmetry 
        sigma=(sigma+sigma')/2;
    end      
end

%% 
%{
% Make some trace plots so that we can examine the output
figure(3)
clf
%Plot beta
subplot(2,2,1);
plot(1:iters,stored(:,1));
ylabel('\beta');
title(strcat('\sigma = ',string(sigma(1,1)),', acceptance rate = ',string(accept/(accept+reject))));

%Plot gamma
subplot(2,2,2);
plot(1:iters,stored(:,2));
ylabel('\gamma');
title(strcat('\sigma = ',string(sigma(2,2)),', acceptance rate = ',string(accept/(accept+reject))));

%Plot I(0) itoa
subplot(2,2,3);
plot(1:iters,stored(:,4));
xlabel("iteration");
ylabel("I(0)");
title(strcat('\sigma = ',string(sigma(4,4)),', acceptance rate = ',string(accept/(accept+reject))));

%Plot delta
subplot(2,2,4);
plot(1:iters,stored(:,3));
xlabel("\delta");
ylabel("I(0)");
title(strcat('\sigma = ',string(sigma(3,3)),', acceptance rate = ',string(accept/(accept+reject))));


%% 

%Plot fit against data
figure(4)
clf
hold on
%First plot the shaded 95% area
x=0:max(data.t);
x2 = [x fliplr(x)];
y1=0.9*quantile(prevalence,[0.975]); %upper CI
y3=0.9*quantile(prevalence,[0.025]); %lower CI
Shaded = [y3 fliplr(y1)];
h2=fill(x2, Shaded, 'b','facealpha',0.3,'EdgeColor','none');


%Then plot median line
h1=plot(0:max(data.t),median(prevalence,1),'b'); %Just plor prevelance?

%Plot data as scatter
h3=scatter(data.t,data.Y,'or');

legend([h1 h2 h3],'Median model prevalence','95% CI model prevalence','Data','Location','Southeast')
xlabel('Days')
ylabel('delta I(t)')
axis([0 max(data.t) 0 Inf])
hold off;
title('Fitted Model Against Data with 95% Credible Interval')
%reject + accept
% return the whole output matrix plus accept and reject counters

%}
output=struct('theta',stored,'prevalence',prevalence,'accept',accept,'reject',reject,'acceptanceRate',accept/(accept+reject),'sigma',sigma);
    
    

