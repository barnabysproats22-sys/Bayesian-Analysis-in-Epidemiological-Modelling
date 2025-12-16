% log-prior for theta
function [lp] = logPrior(theta)

%For beta. Normal distribution
mu = 0.1;
sigma = 0.05;
%lp = -((theta(1)-mu)^2)/(2*sigma^2);
lp = log(normpdf(theta(1),mu,sigma));

%For gamma. Recipricol normal distribution
mu = 0.06;
sigma = 0.001;
%lp = lp + -2*log(theta(2)) - (theta(2)^(-1) - mu)^2/(2*sigma^2);
lp = lp + log(normpdf(theta(2),mu,sigma));


%For delta uniform distribution (but will start low down)

lp = lp + 0; %Unif(0,1) always returns 1 so log gives zero.

%For iota normal distribution
mu = 200;
sigma = 50;
%lp = lp + -((theta(4)-mu)^2)/(2*sigma^2);
lp = lp + log(normpdf(theta(4),mu,sigma));