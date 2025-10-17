close all
clc
clear

load 'loss.mat'
epoch = 35;
x = [1:epoch] * 2362;
plot(x, loss(1,1:epoch), 'r.-', x,loss(2, 1:epoch), 'b+-', 'LineWidth', 2)
legend('train','test')
title('loss curve')
xlabel('iteration')
ylabel('loss')
axis([0 80000 0.03 0.07]);