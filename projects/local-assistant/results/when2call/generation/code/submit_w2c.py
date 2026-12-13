import boto3, time, sys, os, json
B='gpu-workloads-256604024085-us-west-2'
sm=boto3.client('sagemaker',region_name='us-west-2'); s3=boto3.client('s3',region_name='us-west-2')
name='gpu-workloads-w2cgen-'+time.strftime('%m%d-%H%M%S')
img='763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:2.5.1-gpu-py311-cu124-ubuntu22.04-sagemaker'
def ch(n,p): return {'ChannelName':n,'DataSource':{'S3DataSource':{'S3DataType':'S3Prefix','S3Uri':f's3://{B}/{p}/','S3DataDistributionType':'FullyReplicated'}},'InputMode':'File'}
chans=[ch('code','ace/code'),ch('gguf','w2c/gguf')]
have_cache=s3.list_objects_v2(Bucket=B,Prefix='ace/cache/').get('KeyCount',0)>0
if have_cache: chans.append(ch('cache','ace/cache'))
print('cache channel:',have_cache,file=sys.stderr)
sm.create_training_job(TrainingJobName=name,RoleArn='arn:aws:iam::256604024085:role/gpu-workloads-sagemaker-oregon',
 AlgorithmSpecification={'TrainingImage':img,'TrainingInputMode':'File','ContainerEntrypoint':['bash','/opt/ml/input/data/code/job_w2c.sh']},
 InputDataConfig=chans,OutputDataConfig={'S3OutputPath':f's3://{B}/ace/output_w2cgen/'},
 ResourceConfig={'InstanceType':'ml.g5.xlarge','InstanceCount':1,'VolumeSizeInGB':60},
 StoppingCondition={'MaxRuntimeInSeconds':2*3600})
open('/workspace/ace-sm/JOBS.txt','a').write(name+'  '+time.strftime('%Y-%m-%d %H:%M:%S %Z')+'  cache='+str(have_cache)+'\n')
print(name)
