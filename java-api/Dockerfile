# ========================================
# Java API Dockerfile (Spring Boot)
# 轻量化设计，适合便携设备
# ========================================

# 多阶段构建：减少最终镜像体积
FROM eclipse-temurin:17-jre-alpine AS builder

WORKDIR /app/java-api

# 复制并编译Maven项目
COPY pom.xml .
COPY src ./src

RUN apk add --no-cache maven && \
    mvn dependency:go-offline -B && \
    mvn package -DskipTests && \
    apk del maven

# 最终运行阶段
FROM eclipse-temurin:17-jre-alpine

WORKDIR /app

# 从builder复制jar文件
COPY --from=builder /app/java-api/target/*.jar app.jar

# 创建数据目录
RUN mkdir -p /app/data /app/logs

# 环境变量
ENV JAVA_OPTS="-Xms256m -Xmx512m -XX:+UseG1GC"
ENV SPRING_PROFILES_ACTIVE=production

# 端口
EXPOSE 8080

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD wget -q --spider http://localhost:8080/api/health || exit 1

# 启动命令
ENTRYPOINT ["sh", "-c", "java $JAVA_OPTS -jar app.jar"]