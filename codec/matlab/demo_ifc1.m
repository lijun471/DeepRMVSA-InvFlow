function demo_ifc1(outdir)
% End-to-end interface check with generated inputs. Not a paper benchmark.
if nargin < 1, outdir = fullfile(pwd,'outputs_ifc1'); end
assert(~isfolder(outdir) && ~isfile(outdir),'Choose a new output directory.');
mkdir(outdir);
s = rng; cleanup = onCleanup(@() rng(s));
rng(107,'twister');
H=48; W=48; L=24; p=5;
B=0.1+0.8*rand(L,p);
% Smooth abundance maps over a grid, with one peak for each material.
[xx,yy] = meshgrid(linspace(-1,1,W),linspace(-1,1,H));
centres = [-0.7 -0.7; 0.7 -0.7; -0.7 0.7; 0.7 0.7; 0 0];
D = (xx(:)'-centres(:,1)).^2 + (yy(:)'-centres(:,2)).^2;
C=exp(-4*D); C=C./sum(C,1);
Y=B*C+0.002*randn(L,H*W);
file=fullfile(outdir,'synthetic.ifc');
cfg=struct('H',H,'W',W,'p',p,'qbits',8,'iters',1600,'warm',600,...
           'K',3,'lam_vol',0.0001,'lam_enclose',1,'lr',0.001,...
           'seed',107,'polish',0,'verbose',0,'outfile',file);
[nbytes,~]=invflow_encoder(Y,cfg);
[X,A,M]=invflow_decoder(file);
assert(nbytes==dir(file).bytes && nbytes>0);
assert(isequal(size(X),[L,H*W]) && isequal(size(A),[p,H*W]) && isequal(size(M),[L,p]));
assert(all(isfinite([X(:);A(:);M(:)])));
assert(norm(double(X)-double(M)*double(A),'fro')<1e-5*max(norm(double(X),'fro'),1));
save(fullfile(outdir,'decoded.mat'),'X','A','M','-v7');
fprintf('PASS IFC1, %d bytes, %d pixels, %d bands, %d endmembers\n',nbytes,H*W,L,p);
end
