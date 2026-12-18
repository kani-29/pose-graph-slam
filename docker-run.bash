xhost +local:docker

docker run -it \
  --device=nvidia.com/gpu=all \
  --env="DISPLAY=$DISPLAY" \
  --env="QT_X11_NO_MITSHM=1" \
  --env="NO_AT_BRIDGE=1" \
  --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
  --device=/dev/dri:/dev/dri \
  --net=host \
  --name ros-jazzy \
  --rm \
  ubuntu-26 \
  bash
