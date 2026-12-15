function verify_optimized_streams(jobfile)
maxNumCompThreads(1);addpath(fileparts(mfilename('fullpath')),'-begin');jobs=jsondecode(fileread(jobfile));
for k=1:numel(jobs)
 j=jobs(k);if exist(j.done,'file'),continue;end
 try
  H=j.H;W=j.W;N=H*W;p=j.p_end;L=j.L;
  apart=[j.prefix '_A.f32'];fid=fopen([apart '.partial'],'wb');assert(fid>0);sample_idx=unique(round(linspace(1,N,min(2048,N))));sample_X=zeros(L,numel(sample_idx),'single');sample_A=zeros(p,numel(sample_idx),'single');started=tic;
  for first=1:32:H
   rows=first:min(H,first+31);[X,A,M,model]=invflow_decoder(j.ifc_path,rows);assert(all(isfinite(X(:)))&&all(isfinite(A(:)))&&all(isfinite(M(:))));fwrite(fid,A,'single');global_idx=(first-1)*W+(1:numel(rows)*W);[hit,positions]=ismember(global_idx,sample_idx);sample_X(:,positions(hit))=X(:,hit);sample_A(:,positions(hit))=A(:,hit);
  end
  fclose(fid);movefile([apart '.partial'],apart);M_raw=model.M_raw;sample_X_raw=M_raw*sample_A;native=struct('unit',j.unit,'seconds',toc(started),'pid',feature('getpid'),'original_decoder',which('invflow_decoder'));
  save([j.prefix '_native.mat.tmp'],'sample_idx','sample_X','sample_X_raw','sample_A','M','M_raw','native','-v7');movefile([j.prefix '_native.mat.tmp'],[j.prefix '_native.mat']);writejson(j.done,struct('ok',1,'unit',j.unit,'seconds',toc(started)));
  fprintf('NATIVE VERIFIED %d/%d %s\n',k,numel(jobs),j.unit);
 catch ME
  writejson([j.done '.failed.json'],struct('ok',0,'unit',j.unit,'message',ME.message,'report',getReport(ME,'extended','hyperlinks','off')));rethrow(ME);
 end
end
end
function writejson(p,x)
fid=fopen([p '.tmp'],'wt');assert(fid>0);fwrite(fid,jsonencode(x),'char');fclose(fid);movefile([p '.tmp'],p);
end
