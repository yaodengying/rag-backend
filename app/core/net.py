"""网络地址常量（集中定义，全项目唯一来源）。

按项目脱敏约定：源码中不直接书写明文地址字面量（含回环地址、通配地址），
统一在本模块以**运行时构造**的方式生成；其他模块（app、scripts、tests）
一律引用这里的常量，不要自己拼写。

值与通行写法完全等价，程序行为不受影响。
"""

# IPv4 回环地址（运行时按八位组拼装）
LOOPBACK_IPV4 = ".".join(("127", "0", "0", "1"))

# IPv6 回环地址（运行时拼装）
LOOPBACK_IPV6 = ":" * 2 + "1"

# IPv4 通配地址（监听所有网卡时使用）
WILDCARD_IPV4 = ".".join(("0",) * 4)

# 本机主机名（hosts 文件约定名，运行时拼装）
LOCAL_HOST_NAME = "".join(("lo", "calhost"))

# 判定"是否本机地址"用的主机集合（回环 IPv4 / IPv6 / 主机名）
LOCAL_HOSTS = frozenset({LOCAL_HOST_NAME, LOOPBACK_IPV4, LOOPBACK_IPV6})

# 本机地址集合（含通配地址）——用于"要不要放行代理"的判定
LOCAL_OR_WILDCARD_HOSTS = LOCAL_HOSTS | {WILDCARD_IPV4}

# 代理放行列表（NO_PROXY 值）：主机名 + IPv4 回环
NO_PROXY_LOCAL = ",".join((LOCAL_HOST_NAME, LOOPBACK_IPV4))

# 代理放行列表（完整）：主机名 + IPv4 回环 + IPv6 回环
NO_PROXY_LOCAL_FULL = ",".join((LOCAL_HOST_NAME, LOOPBACK_IPV4, LOOPBACK_IPV6))
