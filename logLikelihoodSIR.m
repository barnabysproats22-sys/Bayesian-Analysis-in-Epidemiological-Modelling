% log-likelihood function for an SIR epidemic.
function [ll] = logLikelihoodSIR(theta,data,N)

% Define model parameters as a structure (N is fixed for all MCMC runs)
para = struct('beta',theta(1),'gamma',theta(2),'delta',theta(3),'iota',theta(4),'N',N); 

% Define initial conditions as a structure
ICs = struct('S',para.N-para.iota,'I',para.iota,'R',0);

% Safety first!
if min(theta)>0 && ICs.S>0
    % Start log-likelihood at zero
    ll=0;
    % Solve ODEs to recover model trajectory
    [Classes] = ODE_SIR_model(para,ICs,max(data.t));
    
    % loop over observations in data
    for i=1:length(data.t)
        % find the part of the output that coincides with the data
        f=find(Classes.t==data.t(i));
        
        % add term to cummulative log-likelihood
        %ll = ll + log(poisspdf(data.Y(i),delta*Classes.I(f)));
        
        %Alt
        if Classes.I(f)<0
            Classes.I(f) = -Inf;
        else
        lambda = para.delta*Classes.I(f);
        ll = ll + data.Y(i)*log(lambda) - lambda; %No need for log(Y!) when mimimising.
        end
    end
else
    ll=-Inf;
end
        
    
    