// Reference logger built on HTC's official VUT SDK, to cross-check tracker/vut_client.py.
//
// Writes every pose and status event the SDK delivers to a CSV, so a simultaneous
// `python -m tracker.listen --out x.npz` run can be joined on (device_id, timestamp_ns) by
// tracker/tools/compare_dump.py. The SDK itself is NOT part of this repository: build against
// your VIVE Hub install (see Makefile; VUT_SDK defaults to ~/Downloads/VIVEHub-Linux/sdk).
//
//   ./vut_dump out.csv [seconds=10] [socket=/tmp/vut.sock]
#include "vut/vut_client.h"
#include "vut/vut_types.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s out.csv [seconds] [socket]\n", argv[0]);
        return 2;
    }
    const double seconds = (argc > 2) ? std::atof(argv[2]) : 10.0;
    const char* sock = (argc > 3) ? argv[3] : "/tmp/vut.sock";
    // "x": never overwrite a raw log (fails with EEXIST if the file is already there)
    std::FILE* out = std::fopen(argv[1], "wx");
    if (!out) { std::perror(argv[1]); return 1; }
    std::fprintf(out, "kind,device_id,timestamp_ns,recv_ns,px,py,pz,qx,qy,qz,qw,flags_or_state,serial_or_error\n");

    std::mutex mu;
    std::atomic<long> poses{0}, statuses{0};
    vut::Client cli(sock);
    cli.set_auto_reconnect(true, 200, 2000);
    cli.on_pose([&](const vut::Pose& p) {
        const unsigned long long now = vut::now_ns();
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(out, "pose,%u,%llu,%llu,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%u,%s\n",
                     p.device_id, (unsigned long long)p.timestamp_ns, now,
                     p.position[0], p.position[1], p.position[2],
                     p.orientation[0], p.orientation[1], p.orientation[2], p.orientation[3],
                     p.flags, p.serial);
        ++poses;
    });
    cli.on_status([&](const vut::Status& s) {
        const unsigned long long now = vut::now_ns();
        std::lock_guard<std::mutex> lk(mu);
        std::fprintf(out, "status,%u,%llu,%llu,,,,,,,,%u,%u\n", s.device_id,
                     (unsigned long long)s.timestamp_ns, now, s.state, s.error_code);
        ++statuses;
    });
    cli.on_connection_change([](bool up) { std::fprintf(stderr, "[vut_dump] connection %s\n", up ? "UP" : "DOWN"); });
    if (cli.connect("nero_orca_vut_dump", vut::SUB_ALL) != 0)
        std::fprintf(stderr, "[vut_dump] initial connect failed; retrying\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<long>(seconds * 1000)));
    cli.disconnect();
    std::fclose(out);
    std::fprintf(stderr, "[vut_dump] %ld poses, %ld statuses -> %s\n", poses.load(), statuses.load(), argv[1]);
    return 0;
}
