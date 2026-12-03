
function [R2] = Rsquared(predicted_values, y)
    SStot = sum((y(:)-mean(y(:))).^2);
    SSres = sum((y(:)-predicted_values(:)).^2);
    R2 = 1 - SSres/SStot;
end
