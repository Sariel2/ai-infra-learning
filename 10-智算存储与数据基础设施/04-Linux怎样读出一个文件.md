# Linux怎样读出一个文件

A机有八张A100。加载器在这里打开一个16GiB的文件，几乎马上就返回。接着把整个文件映射到进程地址空间，也很快。等它真正把第一份权重交给GPU时，进度条却停了好一会儿。前两步究竟做了什么？如果改用H机的八张H200，哪段等待有理由变短？

先只看A机上一个进程，假设文件在本机NVMe SSD上，使用启用了extent的ext4文件系统。先不考虑远端存储和GPU直读。用同一个问题贯穿这一课，**加载器要从文件中间取出1GiB，Linux怎么知道该读哪些块，哪些已经不用再读？**

## 先把文件名换成一个可以反复使用的编号

![进程描述符、文件对象与硬链接如何指向同一inode](https://linux-kernel-labs.github.io/refs/heads/master/_images/ditaa-29f54aaa1a85b819ff29cb7d101a4d646b3b0b06.png)

Linux Kernel Labs文件系统课原图 · 进程描述符、文件对象与硬链接如何指向同一inode　[看原图](https://linux-kernel-labs.github.io/refs/heads/master/_images/ditaa-29f54aaa1a85b819ff29cb7d101a4d646b3b0b06.png) · [出处](https://linux-kernel-labs.github.io/refs/heads/master/lectures/fs.html)

从左边找一个文件描述符fd。它是进程表中的小整数，只在这张表里有意义。打开文件时，Linux按路径逐层查找目录项，遇到挂载点就进入相应的文件系统。最终得到对应的文件对象，把通向它的一个编号交给进程。只要这个打开实例还有效，后面读第十段就不必重新从根目录查一次名字。

图中有两处多对一。左边的dup让两个描述符指向同一个打开实例，因此使用普通顺序读取时也共享当前位置。右边的hard link说明两个名字可以指向同一个inode。若进程分别打开这两个名字，它们可以各自从零开始读，同时复用这个文件在内核里的缓存内容。

|查到哪一层|它帮加载器解决什么问题|还不能由此得出什么|
|---|---|---|
|目录项dentry|某个目录下面的这个名字指向谁|该文件的内容是否已在内存|
|索引节点inode|文件类型、大小、权限，以及怎样找到数据|这个进程下次从哪里读|
|打开文件对象file|本次打开方式、当前位置、具体读操作|这个名字以后是否仍指向同一个版本|
|描述符fd|进程再次引用打开对象的入口|另一台机器上的同号描述符是否有任何关系|

[虚拟文件系统VFS](https://docs.kernel.org/filesystems/vfs.html)把这些对象和常见操作组织起来。加载器只要指定文件、起点和长度。它用[pread](https://man7.org/linux/man-pages/man2/pread.2.html)显式报出起点，就不会和共享同一打开实例的其他读取者争抢顺序读的位置。一次调用允许少读，程序还得检查实际返回长度，继续补齐，提前读到文件末尾则要检查截断、索引和版本。

## 同一个16GiB文件，八个进程各读哪段

取一个方便核对的教学文件，只讨论净荷。它装两层，每层8GiB，每层都按连续方向分给八张卡。组内序号从0到7。组内第3号进程要读第一层的第4份，再读第二层的第4份。

|读法|文件净荷中的区间，含起点、不含终点|结果|
|---|---|---|
|第一层|第3GiB到第4GiB|第3号进程拿到1GiB|
|第二层|第11GiB到第12GiB|同一进程再拿到1GiB|
|错误的快捷办法|从第3GiB连续读到第5GiB|总量同为2GiB，后半份却属于第4号进程|

真文件要把索引给出的数据区起点加回来，还要检查张量是否沿着要切的轴连续存放。若按矩阵每行取一小段，目标元素就可能散布在很多区间。把读入字节数对上，只能通过第一道检查。

再往下，文件内的字节偏移也不等于盘上的字节偏移。假设文件系统块为4KiB，忽略文件头，3GiB处的文件逻辑块号是786,432。若某条[ext4的extent记录](https://docs.kernel.org/filesystems/ext4/ifork.html)说从逻辑块786,400开始，连续64块映射到文件系统块900,000起的区域，那么目标就是第900,032块。超过这64块要再查下一条记录。分区、卷管理和盘内映射还会继续变换这个地址。SSD控制器最终才会找到相应闪存位置。

## 第二次快在哪里

![VFS的inode、目录项与页缓存](https://linux-kernel-labs.github.io/refs/heads/master/_images/ditaa-e3a27a84dde42de58bcc5c360e1c4b15062507c2.png)

Linux Kernel Labs文件系统课原图 · VFS的inode、目录项与页缓存　[看原图](https://linux-kernel-labs.github.io/refs/heads/master/_images/ditaa-e3a27a84dde42de58bcc5c360e1c4b15062507c2.png) · [出处](https://linux-kernel-labs.github.io/refs/heads/master/lectures/fs.html)

沿图上方的open和read分头往下看。目录项缓存和inode缓存能省下找名字、取属性的成本。右边的页缓存才存文件数据。图画的是几类缓存之间的关系。一次普通读取并不要求这三个缓存一起命中或一起失效。

假设1GiB已经拆成许多小批读取。第一批发现需要的文件页不在页缓存，内核为它们准备内存，文件系统解析相应区间，把读请求交给块层。遇到连续访问，预读还可能提前取回下一批。这样进程在处理第一批时，盘已经开始读后面的内容。若每次只取很小一段就跳到远处，预读回来的数据也可能一直用不上。

[Linux多队列块层](https://docs.kernel.org/block/blk-mq.html)接收描述块范围和内存片段的I/O。相邻的操作有机会合并，大请求也可能因设备限制被拆开。请求可以在软件队列暂存并由调度器安排，条件满足时也可以直接分派到硬件队列。NVMe驱动再提交命令。常规本地读完成后，数据已到主存中的对应页面。等待这些页的读取者才能继续，普通缓冲读还要把所需部分复制到用户缓冲区。

这条路径解释了三个看似矛盾的观察。1GiB的一次应用请求可能对应很多条设备命令。读1GiB的过程中设备实际读了更多，可能是预读或其他进程贡献了流量。第二遍同样读1GiB而设备几乎没动，也可能成立，数据仍留在该主机的页缓存里。

## mmap和直接读各省掉哪一步

|方式|先得到什么|什么时候还会等|
|---|---|---|
|缓冲式pread|指定区间的数据被复制进用户缓冲区|缺页缓存时要取数，命中仍有复制开销|
|普通文件mmap|进程获准通过一段虚拟地址访问指定文件范围|首次访问尚未建立映射的页会触发缺页处理，可能需要等数据|
|O_DIRECT|在支持的路径上，文件数据可避开通常的页缓存|设备服务、缓冲区准备、地址对齐和完成通知仍需时间|
|io_uring|一套向内核提交操作、领取完成结果的接口|用户需管理未完成请求与缓冲区寿命，实际取数仍依赖所选文件路径|

[mmap](https://man7.org/linux/man-pages/man2/mmap.2.html)让进程可以直接访问文件映射。页已在内存、只缺页表映射时，内核建立映射就能继续。若还需等待从存储取回内容，缺页代价就高得多。多个进程可以共享同机的干净文件页。如果加载器随后还要转成另一种精度，或把不连续的小块整理成连续张量，额外的分配和复制仍然存在。拿到映射地址也没有把数据送进显存。

[O_DIRECT](https://man7.org/linux/man-pages/man2/open.2.html)对用户缓冲区地址、偏移和长度可能有不同的对齐要求，取决于文件系统和版本。有的路径会拒绝不对齐的请求，有的会改走缓冲路径。这里的“直接”也不保证目的地是GPU。至于[io_uring](https://man7.org/linux/man-pages/man7/io_uring.7.html)，可以把它想成进程和内核之间的两本记录，一本登记待办，一本记录完成。NVMe提交队列位于驱动与设备之间。即便两处都叫提交和完成，也不能把一个用户请求和一条盘命令配成固定的一对。

## 动手，把打开、映射和真正触碰页面分开计时

在Linux普通账号下用现成的、允许读取且实验期间不会变化的本地样本。练习只映射开头最多64MiB，每个系统页取一个字节。它观察访问行为，不读取真实模型，不清系统缓存。先确认文件来自本地普通文件系统。如果文件在网络盘，等待还会包括远端路径。

```bash
read -r -p '输入非空教学样本文件路径 ' sample
python3 - "$sample" <<'PY'
import mmap, os, resource, sys, time
now = time.perf_counter
start = now()
with open(sys.argv[1], 'rb') as f:
    opened = now()
    size = min(os.fstat(f.fileno()).st_size, 64 * 2**20)
    if not size:
        raise SystemExit('请换成非空普通文件')
    with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_READ) as view:
        mapped = now()
        print('open_ms', (opened-start)*1000, 'map_and_stat_ms', (mapped-opened)*1000)
        for turn in (1, 2):
            a = resource.getrusage(resource.RUSAGE_SELF)
            t = now()
            check = sum(view[i] for i in range(0, size, mmap.PAGESIZE))
            elapsed = now()-t
            b = resource.getrusage(resource.RUSAGE_SELF)
            print(turn, 'ms', round(1000*elapsed, 3), 'minor', b.ru_minflt-a.ru_minflt,
                  'major', b.ru_majflt-a.ru_majflt, 'sum', check)
PY
```

先看两遍的求和是否一致。这个数只做粗略检查，不能当文件校验摘要。再看访问耗时和进程次缺页、主缺页的增量。若第一遍主缺页很少，也可能是样本早被读过。预读和批量建表都会影响缺页数，一次缺页并不对应固定的一页磁盘流量。脚本还混有Python循环成本，不能拿映射长度除以耗时就报成SSD带宽。

最后回到两台机器。A机上第二个进程可以受益于第一个进程读过的文件页。H机的本地内核没有因此多出同样的缓存。若H机第一次读也快，接着就要判断，它读的是本机盘、共享服务器的缓存，还是事先已经分发到本地的另一份副本。
