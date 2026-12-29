for run in nodes measured; do
  dir=monitor/results/$run
  mkdir -p "$dir/pre"
  (
    cd "$dir"
    echo 0 > status
    echo yes > pass
    echo yes > released
    for phase in before release delayed; do echo 0 > cma-$phase; done
    for device in 0 1 2 3; do
      echo 'Chip Health: OK' >> health
      echo 'Free DDR Capacity(MB): 5083.70' >> memory
      echo "Device ID: $device" >> pcie_err
      awk 'BEGIN{for(i=0;i<28;i++) print "counter: 0"}' >> pcie_err
    done
    cp memory pre/memory
  )
done
