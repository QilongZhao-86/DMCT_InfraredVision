#!/bin/bash
# This shell script downloads all available sequences of "proj_depth" in MS2 dataset 
# if you want to acess the zipped data through website, use below commented lines.

# All sequences of "proj_depth" in MS2 dataset
# https://www.dropbox.com/s/a2nprnbsbra1xfu/_2021-08-06-10-59-33.tar.bz2?dl=0
# https://www.dropbox.com/s/8l0ncccgewjvwhw/_2021-08-06-11-23-45.tar.bz2?dl=0
# https://www.dropbox.com/s/clikuwhzc5jx5ii/_2021-08-06-11-37-46.tar.bz2?dl=0
# https://www.dropbox.com/s/fsnp9qxce6bo1iy/_2021-08-06-16-19-00.tar.bz2?dl=0
# https://www.dropbox.com/s/dpnnxhiit4gwjup/_2021-08-06-16-45-28.tar.bz2?dl=0
# https://www.dropbox.com/s/0saug4cg7l6rp3g/_2021-08-06-16-59-13.tar.bz2?dl=0
# https://www.dropbox.com/s/39j5fjpwqkky6yo/_2021-08-06-17-21-04.tar.bz2?dl=0
# https://www.dropbox.com/s/yxzn75lr6eudoqh/_2021-08-06-17-44-55.tar.bz2?dl=0
# https://www.dropbox.com/s/z29o18vvm2oa8gd/_2021-08-13-15-46-56.tar.bz2?dl=0
# https://www.dropbox.com/s/5h2t3acg40iszel/_2021-08-13-16-08-46.tar.bz2?dl=0
# https://www.dropbox.com/s/31jz6atqp34owh5/_2021-08-13-16-14-48.tar.bz2?dl=0
# https://www.dropbox.com/s/ltdbjpy7d5yan3n/_2021-08-13-16-31-10.tar.bz2?dl=0
# https://www.dropbox.com/s/p3puadu9033wtg7/_2021-08-13-16-50-57.tar.bz2?dl=0
# https://www.dropbox.com/s/86e8bajcpd1twky/_2021-08-13-17-06-04.tar.bz2?dl=0
# https://www.dropbox.com/s/64yripmlcmpu0uq/_2021-08-13-21-18-04.tar.bz2?dl=0
# https://www.dropbox.com/s/zd9hui1qt74vyoe/_2021-08-13-21-36-10.tar.bz2?dl=0
# https://www.dropbox.com/s/ttpki1aoasjq0y9/_2021-08-13-21-58-13.tar.bz2?dl=0
# https://www.dropbox.com/s/bmyo97xb08xm7pi/_2021-08-13-22-03-03.tar.bz2?dl=0
# https://www.dropbox.com/s/j7r70325a3ypbu8/_2021-08-13-22-16-02.tar.bz2?dl=0
# https://www.dropbox.com/s/atbvl0riin33xky/_2021-08-13-22-36-41.tar.bz2?dl=0

mkdir ./proj_depth
cd ./proj_depth
wget --tries=2 -c https://dl.dropboxusercontent.com/s/a2nprnbsbra1xfu/_2021-08-06-10-59-33.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/8l0ncccgewjvwhw/_2021-08-06-11-23-45.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/clikuwhzc5jx5ii/_2021-08-06-11-37-46.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/fsnp9qxce6bo1iy/_2021-08-06-16-19-00.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/dpnnxhiit4gwjup/_2021-08-06-16-45-28.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/0saug4cg7l6rp3g/_2021-08-06-16-59-13.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/39j5fjpwqkky6yo/_2021-08-06-17-21-04.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/yxzn75lr6eudoqh/_2021-08-06-17-44-55.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/z29o18vvm2oa8gd/_2021-08-13-15-46-56.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/5h2t3acg40iszel/_2021-08-13-16-08-46.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/31jz6atqp34owh5/_2021-08-13-16-14-48.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/ltdbjpy7d5yan3n/_2021-08-13-16-31-10.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/p3puadu9033wtg7/_2021-08-13-16-50-57.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/86e8bajcpd1twky/_2021-08-13-17-06-04.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/64yripmlcmpu0uq/_2021-08-13-21-18-04.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/zd9hui1qt74vyoe/_2021-08-13-21-36-10.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/ttpki1aoasjq0y9/_2021-08-13-21-58-13.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/bmyo97xb08xm7pi/_2021-08-13-22-03-03.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/j7r70325a3ypbu8/_2021-08-13-22-16-02.tar.bz2
wget --tries=2 -c https://dl.dropboxusercontent.com/s/atbvl0riin33xky/_2021-08-13-22-36-41.tar.bz2

tar xvjf _2021-08-06-10-59-33.tar.bz2
tar xvjf _2021-08-06-11-23-45.tar.bz2
tar xvjf _2021-08-06-11-37-46.tar.bz2
tar xvjf _2021-08-06-16-19-00.tar.bz2
tar xvjf _2021-08-06-16-45-28.tar.bz2
tar xvjf _2021-08-06-16-59-13.tar.bz2
tar xvjf _2021-08-06-17-21-04.tar.bz2
tar xvjf _2021-08-06-17-44-55.tar.bz2
tar xvjf _2021-08-13-15-46-56.tar.bz2
tar xvjf _2021-08-13-16-08-46.tar.bz2
tar xvjf _2021-08-13-16-14-48.tar.bz2
tar xvjf _2021-08-13-16-31-10.tar.bz2
tar xvjf _2021-08-13-16-50-57.tar.bz2
tar xvjf _2021-08-13-17-06-04.tar.bz2
tar xvjf _2021-08-13-21-18-04.tar.bz2
tar xvjf _2021-08-13-21-36-10.tar.bz2
tar xvjf _2021-08-13-21-58-13.tar.bz2
tar xvjf _2021-08-13-22-03-03.tar.bz2
tar xvjf _2021-08-13-22-16-02.tar.bz2
tar xvjf _2021-08-13-22-36-41.tar.bz2